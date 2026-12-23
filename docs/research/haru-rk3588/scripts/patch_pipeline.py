"""HARU_PIPELINE=1: Haru's codec on threads of its own, beside the text model.

Without it a step encodes the user's frame, runs the text model and decodes the model's frame, one after another.
With it:
  - the decode of frame t runs on a decoder thread while step t+1 computes, and step t+1 returns frame t's audio:
    the audio comes one frame (133 ms) later, and the first step returns a frame of silence;
  - the encode of frame t+1 runs on an encoder thread while step t's text model computes, when the caller has
    given the next frame ahead with Dialogue::set_next() (a file, or a conversation that has fallen behind).
Each thread computes on a CPU backend, an allocator and an NPU backend of its own (HARU_CODEC_THREADS CPU threads
each, default 2); the weights and the codec's states are shared.

usage: patch_pipeline.py <speech.cpp directory>
"""
import sys

root = sys.argv[1]


def edit(name, pairs, marker):
    p = root + "/" + name
    s = open(p).read()
    if marker in s:
        print(name, "already patched")
        return
    for old, new in pairs:
        assert s.count(old) == 1, (name, old[:60], s.count(old))
        s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print(name, "patched")


# an NPU backend and a scheduler for each thread
edit("src/common/backend.cpp", [
    ("    static ggml_backend_t backend = []() -> ggml_backend_t {",
     "    // one for each thread: a backend's contexts and buffers serve one graph at a time (HARU_PIPELINE)\n"
     "    static thread_local ggml_backend_t backend = []() -> ggml_backend_t {"),
], "HARU_PIPELINE")

edit("src/common/graph.cpp", [
    ("            static std::map<ggml_backend_t, ggml_backend_sched_t> scheds;",
     "            static thread_local std::map<ggml_backend_t, ggml_backend_sched_t> scheds;   // per thread, as rknpu_backend()"),
], "per thread, as rknpu_backend()")

# the codec computes on the calling thread's own CPU backend when that is not the thread that made it
edit("src/families/haru/codec.cpp", [
    ('#include "error.h"',
     '#include <cstdlib>\n#include <thread>\n\n#include "backend.h"\n#include "error.h"'),
    ('''/** The state of each convolution of a stack, in the order the stack runs them, in a buffer of the codec's backend. */''',
     '''namespace {

/**
 * The backend and allocator a codec graph computes on: the codec's own on the thread that loaded the program, and on
 * any other thread (HARU_PIPELINE's encoder and decoder threads) a CPU backend of HARU_CODEC_THREADS threads and an
 * allocator that belong to that thread. The weights and states are host memory every CPU backend reads.
 */
struct ThreadDevice {
    ggml_backend_t backend = nullptr;
    ggml_gallocr_t allocr = nullptr;
};

const std::thread::id kMainThread = std::this_thread::get_id();

ThreadDevice thread_device(ggml_backend_t backend, ggml_gallocr_t allocr) {
    if (std::this_thread::get_id() == kMainThread || !is_cpu_backend(backend)) return {backend, allocr};
    static thread_local ThreadDevice own;
    if (!own.backend) {
        const char * env = std::getenv("HARU_CODEC_THREADS");
        const int threads = env && std::atoi(env) > 0 ? std::atoi(env) : 2;
        own.backend = start_device(ggml_backend_get_device(backend), threads);
        own.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(own.backend));
    }
    return own;
}

}  // namespace

/** The state of each convolution of a stack, in the order the stack runs them, in a buffer of the codec's backend. */'''),
], "ThreadDevice")

# the two compute calls (identical lines): replace both
p = root + "/src/families/haru/codec.cpp"
s = open(p).read()
old = "        g.compute(backend_, allocr_);"
if s.count(old) == 2:
    s = s.replace(old, "        const ThreadDevice device = thread_device(backend_, allocr_);\n        g.compute(device.backend, device.allocr);")
    open(p, "w").write(s)
    print("codec.cpp compute calls patched")

edit("src/families/haru/dialogue.h", [
    ("    DialogueFrame step(const std::vector<float> & user, Randomness & r, DialogueStages * stages = nullptr);",
     "    DialogueFrame step(const std::vector<float> & user, Randomness & r, DialogueStages * stages = nullptr);\n\n"
     "    /**\n"
     "     * Gives the frame of the user's audio that the step after the next one will take, so that HARU_PIPELINE encodes it\n"
     "     * while the next step's text model computes. Without HARU_PIPELINE it does nothing.\n"
     "     */\n"
     "    void set_next(const std::vector<float> & user);"),
], "set_next")

edit("src/families/haru/dialogue.cpp", [
    ('''/** The rows of the embedding table HARU_VOCAB keeps, as a matrix of their own on the model's device. */''',
     '''/** A thread that runs one job at a time; post() waits for the job before, and wait() rethrows what a job threw. */
class Worker {
public:
    Worker() : thread_([this] { loop(); }) {}
    ~Worker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }
    void post(std::function<void()> job) {
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = std::move(job);
            busy_ = true;
        }
        wake_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        idle_.wait(lock, [this] { return !busy_; });
        if (error_) {
            const std::exception_ptr e = error_;
            error_ = nullptr;
            std::rethrow_exception(e);
        }
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [this] { return stop_ || busy_; });
                if (stop_) return;
                job = std::move(job_);
            }
            std::exception_ptr error;
            try {
                job();
            } catch (...) {
                error = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = error;
                busy_ = false;
            }
            idle_.notify_all();
        }
    }
    std::mutex mutex_;
    std::condition_variable wake_, idle_;
    std::function<void()> job_;
    std::exception_ptr error_;
    bool busy_ = false, stop_ = false;
    std::thread thread_;
};

/** HARU_PIPELINE=1: the codec's encoder and decoder threads and what they hand over (see Dialogue::step()). */
struct Pipeline {
    Worker encoder, decoder;
    std::vector<float> next_user;              // given ahead by set_next()
    std::vector<float> ahead_user, ahead_mean; // the frame the encoder thread took, and its latent means
    bool ahead = false;
    std::vector<float> latent, audio;          // what the decoder thread decodes, and its result
    bool decoding = false;
};

Pipeline * pipeline() {
    static const bool on = std::getenv("HARU_PIPELINE") && std::atoi(std::getenv("HARU_PIPELINE")) != 0;
    if (!on) return nullptr;
    static Pipeline p;
    return &p;
}

/** The rows of the embedding table HARU_VOCAB keeps, as a matrix of their own on the model's device. */'''),
    ("Dialogue::~Dialogue() = default;",
     '''Dialogue::~Dialogue() {
    if (Pipeline * pl = pipeline()) {   // its jobs read this conversation's codec
        try { pl->encoder.wait(); } catch (...) {}
        try { pl->decoder.wait(); } catch (...) {}
        pl->ahead = pl->decoding = false;
        pl->next_user.clear();
    }
}

void Dialogue::set_next(const std::vector<float> & user) {
    if (Pipeline * pl = pipeline()) pl->next_user = user;
}'''),
    ('''    codec_.reset_encoder();
    codec_.reset_decoder();
    must_speak_ = s.speak_first;''',
     '''    if (Pipeline * pl = pipeline()) {   // a conversation starts with idle threads and nothing handed over
        pl->encoder.wait();
        pl->decoder.wait();
        pl->ahead = pl->decoding = false;
        pl->next_user.clear();
    }
    codec_.reset_encoder();
    codec_.reset_decoder();
    must_speak_ = s.speak_first;'''),
    ('''    const std::vector<float> mean = codec_.encode(user);
    times_.encode += seconds_since(encoding);''',
     '''    Pipeline * pl = pipeline();
    std::vector<float> mean;
    if (pl && pl->ahead) {   // the encoder thread took this frame while the step before computed
        pl->encoder.wait();
        pl->ahead = false;
        if (pl->ahead_user != user) throw std::logic_error("the frame given ahead with set_next() is not the one this step takes");
        mean = pl->ahead_mean;
    } else {
        mean = codec_.encode(user);
    }
    if (pl && !pl->next_user.empty()) {   // and takes the next one while this step computes
        pl->ahead_user.swap(pl->next_user);
        pl->next_user.clear();
        pl->ahead = true;
        pl->encoder.post([this, pl] { pl->ahead_mean = codec_.encode(pl->ahead_user); });
    }
    times_.encode += seconds_since(encoding);'''),
    ('''    f.audio = codec_.decode(latent_last_, 1);
    times_.decode += seconds_since(decoding);''',
     '''    if (Pipeline * pl = pipeline()) {
        // The frame before this one, which the decoder thread decoded while this step computed (silence before the
        // first); this frame's latent goes to the thread and comes back with the next step.
        pl->decoder.wait();
        f.audio = pl->decoding ? pl->audio : std::vector<float>((size_t) codec_.frame_samples(), 0.0f);
        pl->latent = latent_last_;
        pl->decoding = true;
        pl->decoder.post([this, pl] { pl->audio = codec_.decode(pl->latent, 1); });
    } else {
        f.audio = codec_.decode(latent_last_, 1);
    }
    times_.decode += seconds_since(decoding);'''),
    ("#include <thread>", "#include <condition_variable>\n#include <functional>\n#include <mutex>\n#include <stdexcept>\n#include <thread>"),
], "HARU_PIPELINE")

edit("measure/haru-timing.cpp", [
    ('''                const Clock::time_point stepping = Clock::now();
                dialogue.step(user_frame(i), r);''',
     '''                if (i + 1 < frames) dialogue.set_next(user_frame(i + 1));   // HARU_PIPELINE encodes it during this step
                const Clock::time_point stepping = Clock::now();
                dialogue.step(user_frame(i), r);'''),
], "set_next")

edit("src/engines/haru-engine.cpp", [
    ('''            const haru::DialogueFrame f = dialogue_->step(std::vector<float>(heard_.begin() + (std::ptrdiff_t) used, heard_.begin() + (std::ptrdiff_t) (used + frame)), random_);''',
     '''            // a frame that is already here beyond this one is given ahead (HARU_PIPELINE encodes it during this step)
            if (heard_.size() - used >= 2 * frame) {
                dialogue_->set_next(std::vector<float>(heard_.begin() + (std::ptrdiff_t) (used + frame), heard_.begin() + (std::ptrdiff_t) (used + 2 * frame)));
            }
            const haru::DialogueFrame f = dialogue_->step(std::vector<float>(heard_.begin() + (std::ptrdiff_t) used, heard_.begin() + (std::ptrdiff_t) (used + frame)), random_);'''),
], "set_next")
