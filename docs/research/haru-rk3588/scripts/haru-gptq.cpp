// GPTQ 4-bit weight codes for Haru-4B's text model, in the RKNPU2 backend's format (RKNPU_W4_CODES:
// ggml/src/ggml-rknpu2/rknpu2-w4-codes.h): int4 codes in [-7, 7] of each weight row in the backend's rotated basis
// (Hadamard signs from the tensor's name, block-diagonal FWHT), with one scale per row per K chunk.
//
// The Hessians H = X^T X come from the inputs speech.cpp captured with HARU_CAPTURE (capture_calib.sh): one record
// per step, and in it for each layer the float32 inputs of the mixer's projections (2560), of the mixer's output
// projection (4096), of the feed-forward's gate/up (2560) and of its down projection (9216).
//
// A standalone program (no ggml): it reads the GGUF's Q8_0 tensors itself and repeats the backend's rotation.
//
// build: g++ -O3 -march=native -fopenmp -std=c++17 haru-gptq.cpp -I<repo>/docs/backend/rknpu2-w4a4-sim \
//            -I<repo>/ggml/src/ggml-rknpu2 -o haru-gptq
// Threads: OMP_NUM_THREADS (the workstation overheated with 12; 4 is the limit there).
// usage: haru-gptq <Haru-4B-Q8_0.gguf> <capture dir> <out dir> [--rtn] [--kseg n] [--clip c] [--layers a-b]
//                  [--only substr[,substr...]] [--max-frames n] [--damp d] [--holdout substr,...]
//   --rtn        round to nearest with the same scales (the reference GPTQ improves on)
//   --kseg n     scale chunk along K (default 8192, the backend's K segment)
//   --clip c     scale = c * amax / 7 (default 0.93, the backend's RKNPU_B_CLIP)
//   --damp d     GPTQ's damping, as a share of H's mean diagonal (default 0.01)
//   --holdout s  leave the capture files whose names contain s (comma-separated) out of H, and also print the
//                output error on them
#include "gptq.h"
#include "rknpu2-w4-codes.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <dirent.h>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ---- GGUF (v3): just the tensor table and the data ----
struct Tensor { std::string name; std::vector<uint64_t> dims; uint32_t type = 0; uint64_t offset = 0; };

struct Gguf {
    const uint8_t * base = nullptr;
    size_t size = 0, at = 0;
    uint64_t data_offset = 0;
    std::map<std::string, Tensor> tensors;

    template <class T> T get() { T v; memcpy(&v, base + at, sizeof v); at += sizeof v; return v; }
    std::string str() { const uint64_t n = get<uint64_t>(); std::string s((const char *) base + at, n); at += n; return s; }
    void skip_value(uint32_t type) {
        static const size_t sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type == 8) { str(); return; }
        if (type == 9) {
            const uint32_t inner = get<uint32_t>();
            const uint64_t n = get<uint64_t>();
            for (uint64_t i = 0; i < n; i++) skip_value(inner);
            return;
        }
        if (type > 12) throw std::runtime_error("unknown GGUF value type");
        at += sizes[type];
    }
    explicit Gguf(const std::string & path) {
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct stat st;
        fstat(fd, &st);
        size = (size_t) st.st_size;
        base = (const uint8_t *) mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
        if (memcmp(base, "GGUF", 4) != 0) throw std::runtime_error(path + " is not GGUF");
        at = 4;
        const uint32_t version = get<uint32_t>();
        if (version != 3) throw std::runtime_error("GGUF version is not 3");
        const uint64_t n_tensors = get<uint64_t>(), n_kv = get<uint64_t>();
        uint32_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; i++) {
            const std::string key = str();
            const uint32_t type = get<uint32_t>();
            if (key == "general.alignment" && type == 4) alignment = get<uint32_t>();
            else skip_value(type);
        }
        for (uint64_t i = 0; i < n_tensors; i++) {
            Tensor t;
            t.name = str();
            const uint32_t n_dims = get<uint32_t>();
            for (uint32_t d = 0; d < n_dims; d++) t.dims.push_back(get<uint64_t>());
            t.type = get<uint32_t>();
            t.offset = get<uint64_t>();
            tensors[t.name] = t;
        }
        data_offset = (at + alignment - 1) / alignment * alignment;
    }
};

const uint32_t kTypeQ8_0 = 8;   // GGML_TYPE_Q8_0: blocks of a float16 scale and 32 int8

float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31, exp = (h >> 10) & 0x1f, man = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {
            int e = -1;
            uint32_t m = man;
            do { e++; m <<= 1; } while (!(m & 0x400));
            bits = sign | (uint32_t) (127 - 15 - e) << 23 | (m & 0x3ff) << 13;
        }
    } else if (exp == 31) bits = sign | 0x7f800000u | man << 13;
    else bits = sign | (exp - 15 + 127) << 23 | man << 13;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/** Row `n` of a Q8_0 matrix of K columns. */
void q8_row(const uint8_t * data, int K, int n, float * out) {
    const uint8_t * row = data + (size_t) n * (K / 32) * 34;
    for (int b = 0; b < K / 32; b++) {
        uint16_t h;
        memcpy(&h, row + (size_t) b * 34, 2);
        const float d = half_to_float(h);
        const int8_t * q = (const int8_t *) row + (size_t) b * 34 + 2;
        for (int i = 0; i < 32; i++) out[b * 32 + i] = d * q[i];
    }
}

// ---- the backend's rotation (rknpu2-calibration.cpp, RKNPU_HADAMARD_BLOCK=1) ----
int block_len(int K) { return K & (-K); }

void fwht(float * d, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int a = 0; a < n; a += 2 * h)
            for (int j = a; j < a + h; j++) { const float x = d[j], y = d[j + h]; d[j] = x + y; d[j + h] = x - y; }
}

std::vector<float> signs(uint64_t seed, int K) {
    std::vector<float> s((size_t) K);
    std::mt19937 gen((std::mt19937::result_type) seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (int k = 0; k < K; k++) s[(size_t) k] = d(gen) == 0 ? -1.0f : 1.0f;
    return s;
}

// ---- captures ----
bool name_has(const std::string & name, const std::string & list) {
    size_t at = 0;
    while (at <= list.size()) {
        const size_t comma = list.find(',', at);
        const std::string sub = list.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (!sub.empty() && name.find(sub) != std::string::npos) return true;
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return false;
}


const int kLayers = 32;
const int kWidths[4] = {2560, 4096, 2560, 9216};   // mixer in, mixer out-projection in, ffn in, ffn down in
const int kRecord = 2560 + 4096 + 2560 + 9216;     // floats of one layer

struct Captures {
    std::vector<int> fds;
    std::vector<int64_t> frames;
    int64_t total = 0;
    /** The captures of `dir` whose file names contain `holdout` (when `held`), or those that do not. */
    Captures(const std::string & dir, int64_t max_frames, const std::string & holdout = "", bool held = false) {
        DIR * d = opendir(dir.c_str());
        if (!d) throw std::runtime_error("cannot read " + dir);
        std::vector<std::string> names;
        while (dirent * e = readdir(d)) {
            const std::string n = e->d_name;
            if (n.size() > 4 && n.substr(n.size() - 4) == ".bin" && (holdout.empty() ? !held : name_has(n, holdout) == held)) names.push_back(n);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        for (const std::string & n : names) {
            const int fd = open((dir + "/" + n).c_str(), O_RDONLY);
            struct stat st;
            fstat(fd, &st);
            int64_t f = st.st_size / ((int64_t) kLayers * kRecord * 4);
            if (max_frames > 0) f = std::min(f, std::max<int64_t>(0, max_frames - total));
            fds.push_back(fd);
            frames.push_back(f);
            total += f;
        }
        if (total == 0 && !held) throw std::runtime_error("no captured frames in " + dir);
    }
    /** The inputs `slot` of `layer` at every frame, column-major: out[k * total + f]. */
    void read(int layer, int slot, std::vector<float> & out) const {
        const int K = kWidths[slot];
        int64_t in_layer = 0;
        for (int s = 0; s < slot; s++) in_layer += kWidths[s];
        out.assign((size_t) K * total, 0.0f);
        std::vector<float> row((size_t) K);
        int64_t f0 = 0;
        for (size_t i = 0; i < fds.size(); i++) {
            for (int64_t f = 0; f < frames[i]; f++) {
                const off_t at = ((off_t) f * kLayers * kRecord + (off_t) layer * kRecord + in_layer) * 4;
                if (pread(fds[i], row.data(), (size_t) K * 4, at) != (ssize_t) K * 4) throw std::runtime_error("short read of a capture");
                for (int k = 0; k < K; k++) out[(size_t) k * total + f0 + f] = row[(size_t) k];
            }
            f0 += frames[i];
        }
    }
};

/** H = X^T X (K x K, row-major, symmetric) of column-major X. */
std::vector<double> hessian(const std::vector<float> & X, int K, int64_t F) {
    std::vector<double> H((size_t) K * K);
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < K; i++) {
        const float * a = &X[(size_t) i * F];
        for (int j = 0; j <= i; j++) {
            const float * b = &X[(size_t) j * F];
            double sum = 0;
            for (int64_t f0 = 0; f0 < F; f0 += 512) {   // float within a chunk, double across chunks
                float part = 0;
                const int64_t f1 = std::min(F, f0 + 512);
                for (int64_t f = f0; f < f1; f++) part += a[f] * b[f];
                sum += part;
            }
            H[(size_t) i * K + j] = sum;
        }
    }
    for (int i = 0; i < K; i++)
        for (int j = i + 1; j < K; j++) H[(size_t) i * K + j] = H[(size_t) j * K + i];
    return H;
}

/** sum over rows of d H d^T for d = W - codes x scale, over the rows `rows` (every `step`th), and of w H w^T. */
void output_error(const std::vector<float> & W, const std::vector<int8_t> & codes, const std::vector<float> & scales, int N, int K, int kseg,
                  const std::vector<double> & H, int step, double * err, double * ref) {
    double e = 0, r = 0;
    #pragma omp parallel for reduction(+ : e, r) schedule(dynamic, 1)
    for (int n = 0; n < N; n += step) {
        std::vector<double> d((size_t) K), w((size_t) K);
        for (int k = 0; k < K; k++) {
            w[(size_t) k] = W[(size_t) n * K + k];
            d[(size_t) k] = w[(size_t) k] - codes[(size_t) n * K + k] * (double) scales[(size_t) (k / kseg) * N + n];
        }
        for (int i = 0; i < K; i++) {
            const double * h = &H[(size_t) i * K];
            double hd = 0, hw = 0;
            for (int j = 0; j < K; j++) { hd += h[j] * d[(size_t) j]; hw += h[j] * w[(size_t) j]; }
            e += d[(size_t) i] * hd;
            r += w[(size_t) i] * hw;
        }
    }
    *err = e;
    *ref = r;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <capture dir> <out dir> [--rtn] [--kseg n] [--clip c] [--layers a-b] [--only substr,...] [--max-frames n]\n", argv[0]);
        return 2;
    }
    bool rtn_only = false;
    int kseg_opt = 8192, first = 0, last = kLayers - 1;
    float clip = 0.93f;
    int64_t max_frames = 0;
    double damp = 0.01;
    std::string only, holdout;
    for (int i = 4; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--rtn") rtn_only = true;
        else if (a == "--kseg" && i + 1 < argc) kseg_opt = atoi(argv[++i]);
        else if (a == "--clip" && i + 1 < argc) clip = (float) atof(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) { sscanf(argv[++i], "%d-%d", &first, &last); }
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a == "--max-frames" && i + 1 < argc) max_frames = atoll(argv[++i]);
        else if (a == "--damp" && i + 1 < argc) damp = atof(argv[++i]);
        else if (a == "--holdout" && i + 1 < argc) holdout = argv[++i];
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    try {
        Gguf g(argv[1]);
        Captures cap(argv[2], max_frames, holdout, false);
        Captures held(argv[2], 0, holdout, true);
        const std::string out_dir = argv[3];
        mkdir(out_dir.c_str(), 0755);
        fprintf(stderr, "%lld captured frames (%lld held out), %s, kseg %d, clip %.2f, damping %.3f\n", (long long) cap.total, (long long) held.total, rtn_only ? "RTN" : "GPTQ", kseg_opt, clip, damp);
        double sum_rtn = 0, sum_gptq = 0;
        int count = 0;
        for (int l = first; l <= last; l++) {
            const std::string p = "blk." + std::to_string(l) + ".";
            const bool attention = g.tensors.count(p + "attn_q") > 0;
            // the weights of each captured input
            const std::vector<std::vector<std::string>> by_slot = {
                attention ? std::vector<std::string>{"attn_q", "attn_k", "attn_v", "attn_gate"} : std::vector<std::string>{"ssm_in_qkv", "ssm_in_z"},
                {attention ? "attn_output" : "ssm_out"},
                {"ffn_gate", "ffn_up"},
                {"ffn_down"}};
            for (int slot = 0; slot < 4; slot++) {
                // a weight whose codes are already in the output directory, whole, is kept (a run that was stopped resumes)
                const auto written = [&](const std::string & name) {
                    rknpu_w4_header h0;
                    std::vector<float> s0;
                    std::vector<uint8_t> c0;
                    return rknpu_w4_read(out_dir + "/" + name + ".w4", h0, s0, c0) && h0.K == kWidths[slot] && h0.kseg == kseg_opt;
                };
                bool any = false;
                for (const std::string & w : by_slot[(size_t) slot]) any = any || ((only.empty() || name_has(p + w, only)) && !written(p + w));
                if (!any) continue;
                const int K = kWidths[slot];
                const double t0 = now();
                std::vector<double> H;
                if (!rtn_only || true) {
                    std::vector<float> X;
                    cap.read(l, slot, X);
                    H = hessian(X, K, cap.total);
                }
                std::vector<double> Hh;
                if (held.total > 0) {
                    std::vector<float> X;
                    held.read(l, slot, X);
                    Hh = hessian(X, K, held.total);
                }
                const double t_h = now() - t0;
                for (const std::string & w : by_slot[(size_t) slot]) {
                    const std::string name = p + w;
                    if (!only.empty() && !name_has(name, only)) continue;
                    if (written(name)) { printf("%-22s kept\n", name.c_str()); continue; }
                    const auto it = g.tensors.find(name);
                    if (it == g.tensors.end()) throw std::runtime_error("the model has no tensor " + name);
                    const Tensor & t = it->second;
                    if (t.type != kTypeQ8_0 || t.dims.size() != 2 || (int) t.dims[0] != K) throw std::runtime_error(name + " is not a Q8_0 matrix of the expected width");
                    const int N = (int) t.dims[1];
                    const uint8_t * data = g.base + g.data_offset + t.offset;
                    const size_t bytes = (size_t) N * (K / 32) * 34;

                    rknpu_w4_header h;
                    h.K = K; h.K_op = K; h.N = N; h.hb = block_len(K);
                    h.kseg = kseg_opt;
                    h.seed = rknpu_w4_sign_seed(name.c_str(), K, false);
                    h.data_hash = rknpu_w4_data_hash(data, bytes);
                    const int kseg = h.kseg, chunks = h.n_chunks();
                    const std::vector<float> s = signs(h.seed, K);

                    // the rotated weights, one row per output channel
                    const double t1 = now();
                    std::vector<float> W((size_t) N * K);
                    #pragma omp parallel for
                    for (int n = 0; n < N; n++) {
                        float * row = &W[(size_t) n * K];
                        q8_row(data, K, n, row);
                        for (int k = 0; k < K; k++) row[k] *= s[(size_t) k];
                        for (int b0 = 0; b0 < K; b0 += h.hb) fwht(row + b0, h.hb);
                    }
                    std::vector<float> scales((size_t) chunks * N, 1.0f);
                    #pragma omp parallel for
                    for (int n = 0; n < N; n++) {
                        for (int c = 0; c < chunks; c++) {
                            float amax = 0;
                            for (int k = c * kseg; k < std::min(K, (c + 1) * kseg); k++) amax = std::max(amax, std::fabs(W[(size_t) n * K + k]));
                            scales[(size_t) c * N + n] = amax == 0.0f ? 1.0f : clip * amax / 7.0f;
                        }
                    }
                    const std::vector<double> Hr = gptq::rotate(H, K, h.hb, s.data());

                    std::vector<int8_t> rtn((size_t) N * K), codes;
                    #pragma omp parallel for
                    for (int n = 0; n < N; n++)
                        for (int k = 0; k < K; k++) rtn[(size_t) n * K + k] = gptq::q4(W[(size_t) n * K + k], scales[(size_t) (k / kseg) * N + n]);
                    const int step = std::max(1, N / 48);
                    double e_rtn = 0, ref = 0, e_gptq = 0;
                    output_error(W, rtn, scales, N, K, kseg, Hr, step, &e_rtn, &ref);
                    bool ok = true;
                    if (rtn_only) codes = rtn;
                    else {
                        std::vector<double> U, Hd = Hr;
                        if (damp > 0.01) {   // hinv_upper() adds 1% of the mean diagonal itself
                            double mean = 0;
                            for (int k = 0; k < K; k++) mean += Hd[(size_t) k * K + k];
                            mean /= K;
                            for (int k = 0; k < K; k++) Hd[(size_t) k * K + k] += (damp - 0.01) * mean;
                        }
                        ok = gptq::hinv_upper(Hd, K, U);
                        if (ok) {
                            codes.resize((size_t) N * K);
                            #pragma omp parallel for schedule(dynamic, 4)
                            for (int n = 0; n < N; n++) {
                                std::vector<double> wr(W.begin() + (size_t) n * K, W.begin() + (size_t) (n + 1) * K);
                                for (int k = 0; k < K; k++) {
                                    const double sc = scales[(size_t) (k / kseg) * N + n];
                                    const int8_t q = gptq::q4(wr[(size_t) k], sc);
                                    codes[(size_t) n * K + k] = q;
                                    const double * u = &U[(size_t) k * K];
                                    const double e = (wr[(size_t) k] - q * sc) / u[k];
                                    for (int j = k + 1; j < K; j++) wr[(size_t) j] -= e * u[j];
                                }
                            }
                        } else {
                            fprintf(stderr, "%s: H is not positive definite, rounded to nearest\n", name.c_str());
                            codes = rtn;
                        }
                    }
                    output_error(W, codes, scales, N, K, kseg, Hr, step, &e_gptq, &ref);
                    double held_rtn = 0, held_gptq = 0;
                    if (held.total > 0) {   // the same errors on the sessions kept out of the calibration
                        const std::vector<double> Hhr = gptq::rotate(Hh, K, h.hb, s.data());
                        double e1 = 0, e2 = 0, r = 0;
                        output_error(W, rtn, scales, N, K, kseg, Hhr, step, &e1, &r);
                        output_error(W, codes, scales, N, K, kseg, Hhr, step, &e2, &r);
                        held_rtn = std::sqrt(e1 / r);
                        held_gptq = std::sqrt(e2 / r);
                    }

                    std::vector<uint8_t> packed((size_t) N * (K / 2));
                    #pragma omp parallel for
                    for (int n = 0; n < N; n++)
                        for (int k = 0; k < K; k += 2)
                            packed[(size_t) n * (K / 2) + k / 2] = (uint8_t) ((codes[(size_t) n * K + k] & 0x0f) | ((codes[(size_t) n * K + k + 1] & 0x0f) << 4));
                    if (!rknpu_w4_write(out_dir + "/" + name + ".w4", h, scales, packed)) throw std::runtime_error("cannot write the codes of " + name);
                    const double r_rtn = std::sqrt(e_rtn / ref), r_gptq = std::sqrt(e_gptq / ref);
                    sum_rtn += r_rtn; sum_gptq += r_gptq; count++;
                    printf("%-22s K %5d N %5d  output error: rtn %6.2f%%  %s %6.2f%%", name.c_str(), K, N, 100 * r_rtn, rtn_only ? "rtn " : "gptq", 100 * r_gptq);
                    if (held.total > 0) printf("   held out: rtn %6.2f%%  %s %6.2f%%", 100 * held_rtn, rtn_only ? "rtn " : "gptq", 100 * held_gptq);
                    printf("   (H %.0f s, weight %.0f s)\n", t_h, now() - t1);
                    fflush(stdout);
                }
            }
        }
        if (count) printf("mean output error over %d weights: rtn %.2f%%  written %.2f%%\n", count, 100 * sum_rtn / count, 100 * sum_gptq / count);
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
