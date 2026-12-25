// Writes precomputed W4A4 weight codes for the RKNPU2 backend (RKNPU_W4_CODES; format in
// ggml/src/ggml-rknpu2/rknpu2-w4-codes.h), one file per weight the backend would run on W4A4 (Q4_0 2D weights,
// or the names given).
// Every mode takes [--target <model.gguf>]: the GGUF the codes will run with (default: weights.gguf); each file
// records the hash of that tensor's bytes there, and the backend uses the codes only for those exact weights.
//   gptq-w4 <weights.gguf> <out dir> --zero  [--names a,b,...]   all-zero codes (test: proves the codes are used)
//   gptq-w4 <weights.gguf> <out dir> --rtn   [--names a,b,...]   the backend's own rounding (test: bit identity)
//   gptq-w4 <weights.gguf> <out dir> --gptq --calib-model <q8.gguf> --calib-text <file> [--chunks 64] [--clip c]
//       [--calib-inputs <file>]  adds decoder inputs recorded with LLAMA_DUMP_DECODE_INPUTS=<file> (speech frames)
//       GPTQ: H = X^T X per matmul input from a CPU prefill of --calib-model over --chunks x 512 tokens of
//       --calib-text (evenly spaced offsets), rotated per weight with its Hadamard signs; codes per row with
//       one scale (clip * amax / 7, default the backend's b_clip). K_op > 4096: H's Hadamard-block diagonal
//       (exact for those blocks: the rotation is block-diagonal with the same blocks). Weights whose K_op
//       exceeds one K segment (8192) or with K_op != K are rounded (RTN), with a note.
// Build on the board from the repo root ($UP: an upstream CPU build for ggml/gguf):
//   g++ -O3 -march=native -fopenmp -std=c++17 docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp \
//       ggml/src/ggml-rknpu2/rknpu2-calibration.cpp ggml/src/ggml-rknpu2/rknpu2-quantization.cpp \
//       -Iggml/src/ggml-rknpu2 -Iggml/src -I$UP/include -I$UP/ggml/include -L$UP/build/bin -lllama -lggml -lggml-base \
//       -Wl,-rpath,$UP/build/bin -o gptq-w4
#include "gptq.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "rknpu2-calibration.h"
#include "rknpu2-quantization.h"
#include "rknpu2-w4-codes.h"

#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <map>
#include <random>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static bool shared_signs() {
    const char* e = std::getenv("RKNPU_SHARED_SIGNS");
    return e != nullptr && std::atoi(e) == 1;
}

// The backend's K segments: chunks of max_k_limit (8192, a multiple of k_align 32) when K_op exceeds it;
// its per-channel weight scale is per row per segment
static const int KSEG = 8192;

// rotated row r of weight t (as dequantize_tensor_segment: dequantize, signs, hadamard_transform)
static void rotated_row(const ggml_tensor* t, const rknpu_w4_header& h, const std::vector<float>& s, int r, std::vector<float>& out) {
    std::vector<float> raw(h.K), sg(h.K);
    ggml_get_type_traits(t->type)->to_float((const char*)t->data + (size_t)r * t->nb[1], raw.data(), h.K);
    for (int k = 0; k < h.K; ++k) sg[k] = raw[k] * s[k];
    out.assign(h.K_op, 0.0f);
    rknpu2_calibration::hadamard_transform(out.data(), sg.data(), h.K, h.K_op);
}

static std::vector<float> signs(const rknpu_w4_header& h) {
    std::vector<float> s(h.K_op, 1.0f);
    std::mt19937 gen((std::mt19937::result_type)h.seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (int k = 0; k < h.K_op; ++k) s[k] = d(gen) == 0 ? -1.0f : 1.0f;
    return s;
}

// round to nearest, per row per K chunk: scale = b_clip * amax / 7 (the backend's per-channel INT4 path)
static void rtn(const ggml_tensor* t, const rknpu_w4_header& h, std::vector<float>& scales, std::vector<uint8_t>& codes) {
    const std::vector<float> s = signs(h);
    const int nc = h.n_chunks();
    scales.assign((size_t)nc * h.N, 1.0f);
    #pragma omp parallel for
    for (int r = 0; r < h.N; ++r) {
        std::vector<float> row;
        rotated_row(t, h, s, r, row);
        for (int c = 0; c < nc; ++c) {
            const int off = c * h.kseg, len = std::min(h.kseg, h.K_op - off);
            const float amax = rknpu2_quantization::amax_fp32(row.data() + off, len);
            const float sc = amax == 0.0f ? 1.0f : rknpu2_calibration::b_clip_factor() * amax / 7.0f;
            scales[(size_t)c * h.N + r] = sc;
            rknpu2_quantization::quantize_fp32_to_int4_packed(row.data() + off, codes.data() + (size_t)r * (h.K_op / 2) + off / 2, len, sc);
        }
    }
}


// ---- calibration: H = X^T X per distinct matmul input (key: the input tensor's name) ----
struct Acc { int K = 0, blk = 0; std::vector<double> H; };   // blk = K (full) or the Hadamard block (diagonal blocks)
static std::map<std::string, Acc> g_acc;
static std::map<std::string, std::string> g_key_of;          // weight name -> input key
static std::set<std::string> g_done_chunk;                    // keys accumulated in the current chunk

static bool calib_cb(struct ggml_tensor* t, bool ask, void*) {
    if (t->op != GGML_OP_MUL_MAT) return false;
    const ggml_tensor* w = t->src[0];
    const ggml_tensor* x = t->src[1];
    const std::string wn = w->name;
    if (wn.rfind("blk.", 0) != 0 || x->type != GGML_TYPE_F32 || w->ne[1] < 64) return false;
    if (ask) return true;
    // key: the weight's layer + the input's name. The input name alone is not unique: e.g. LFM3's attention and
    // short-convolution outputs are unnamed reshapes, all called " (reshaped)" in every layer
    const size_t dot = wn.find('.', 4);
    const std::string key = wn.substr(0, dot) + "/" + (x->name[0] ? std::string(x->name) : wn);
    g_key_of[wn] = key;
    if (g_done_chunk.count(key)) return true;
    g_done_chunk.insert(key);
    const int K = (int)x->ne[0];
    const int64_t R = x->ne[1] * x->ne[2] * x->ne[3];
    Acc& a = g_acc[key];
    if (a.H.empty()) {
        a.K = K;
        a.blk = K > 4096 ? rknpu2_calibration::hadamard_block_len(K) : K;
        a.H.assign((size_t)(K / a.blk) * a.blk * a.blk, 0.0);
    }
    std::vector<float> X((size_t)K * R), XT((size_t)K * R);
    ggml_backend_tensor_get(x, X.data(), 0, ggml_nbytes(x));
    for (int64_t r = 0; r < R; ++r) for (int k = 0; k < K; ++k) XT[(size_t)k * R + r] = X[(size_t)r * K + k];
    const int nb = K / a.blk, B = a.blk;
    #pragma omp parallel for schedule(dynamic, 8)
    for (int idx = 0; idx < nb * B; ++idx) {
        const int b = idx / B, i = idx % B;
        const float* xi = &XT[(size_t)(b * B + i) * R];
        double* h = &a.H[(size_t)b * B * B + (size_t)i * B];
        for (int j = 0; j <= i; ++j) {
            const float* xj = &XT[(size_t)(b * B + j) * R];
            float v = 0;
            #pragma omp simd reduction(+:v)
            for (int64_t r = 0; r < R; ++r) v += xi[r] * xj[r];
            h[j] += v;
        }
    }
    return true;
}

// --calib-inputs: the decoder inputs recorded with LLAMA_DUMP_DECODE_INPUTS (tokens and embd rows, e.g. the audio
// frames of spoken conversations). A position that does not follow the previous one cuts the sequence back to it.
static long calibrate_inputs(llama_context* ctx, const llama_model* model, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path); return -1; }
    const int n_embd = llama_model_n_embd_inp(model);
    const int n_ctx = (int)llama_n_ctx(ctx);
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    std::vector<llama_token> toks; std::vector<float> embd; std::vector<llama_pos> pos;
    long total = 0, skipped = 0; int last = -1;
    auto flush = [&]() -> bool {
        const int n = (int)pos.size();
        if (n == 0) return true;
        const bool is_embd = toks.empty();
        llama_batch b = llama_batch_init(n, is_embd ? n_embd : 0, 1);
        b.n_tokens = n;
        for (int i = 0; i < n; ++i) { b.pos[i] = pos[i]; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = 0; if (!is_embd) b.token[i] = toks[i]; }
        if (is_embd) memcpy(b.embd, embd.data(), embd.size() * sizeof(float));
        g_done_chunk.clear();
        const int ret = llama_decode(ctx, b);
        llama_batch_free(b);
        total += n; toks.clear(); embd.clear(); pos.clear();
        if (ret != 0) { fprintf(stderr, "decode of recorded inputs failed\n"); return false; }
        return true;
    };
    int32_t rec[2];
    std::vector<float> row((size_t)n_embd);
    while (fread(rec, sizeof(int32_t), 2, f) == 2) {
        const bool is_embd = rec[1] < 0;
        if (is_embd && fread(row.data(), sizeof(float), (size_t)n_embd, f) != (size_t)n_embd) break;
        if (rec[0] >= n_ctx) { skipped++; continue; }
        const bool run_breaks = rec[0] != last + 1 || (int)pos.size() >= 256 || (!pos.empty() && is_embd != toks.empty());
        if (run_breaks && !flush()) { fclose(f); return -1; }
        if (rec[0] != last + 1) {
            if (rec[0] == 0) llama_memory_clear(mem, true); else llama_memory_seq_rm(mem, 0, rec[0], -1);
        }
        pos.push_back(rec[0]);
        if (is_embd) embd.insert(embd.end(), row.begin(), row.end()); else toks.push_back(rec[1]);
        last = rec[0];
        if (total % 2048 < 16) fprintf(stderr, "\rrecorded inputs: %ld", total);
    }
    fclose(f);
    if (!flush()) return -1;
    fprintf(stderr, "\n");
    if (skipped) printf("recorded inputs: %ld positions beyond the context of %d skipped\n", skipped, n_ctx);
    return total;
}

static bool calibrate(const char* model_path, const char* text_path, int chunks, const char* inputs_path) {
    std::ifstream in(text_path); std::stringstream ss; ss << in.rdbuf();
    const std::string text = ss.str();
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path, mp);
    if (!model) return false;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = inputs_path ? 4096 : 512; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.cb_eval = calib_cb; cp.cb_eval_user_data = nullptr;
    llama_context* ctx = llama_init_from_model(model, cp);
    const llama_vocab* vocab = llama_model_get_vocab(model);
    const size_t span = 6000;
    for (int c = 0; c < chunks; ++c) {
        const size_t off = (text.size() - span - 1) * c / std::max(1, chunks - 1);
        const std::string piece = text.substr(off, span);
        std::vector<llama_token> tok(piece.size() + 16);
        const int n = llama_tokenize(vocab, piece.c_str(), (int)piece.size(), tok.data(), (int)tok.size(), true, false);
        if (n < 512) { fprintf(stderr, "chunk %d: only %d tokens\n", c, n); return false; }
        llama_memory_clear(llama_get_memory(ctx), true);
        g_done_chunk.clear();
        if (llama_decode(ctx, llama_batch_get_one(tok.data(), 512)) != 0) { fprintf(stderr, "decode failed\n"); return false; }
        fprintf(stderr, "\rcalibration chunk %d/%d", c + 1, chunks);
    }
    fprintf(stderr, "\n");
    long n_rec = 0;
    if (inputs_path && (n_rec = calibrate_inputs(ctx, model, inputs_path)) < 0) return false;
    if (inputs_path) printf("calibration: %ld recorded positions from %s\n", n_rec, inputs_path);
    llama_free(ctx);
    llama_model_free(model);
    size_t bytes = 0; for (auto& e : g_acc) bytes += e.second.H.size() * 8;
    printf("calibration: %d chunks x 512 tokens, %zu inputs, %.2f GB of Hessians\n", chunks, g_acc.size(), bytes / 1e9);
    return true;
}

static bool gptq_tensor(const ggml_tensor* t, rknpu_w4_header& h, float clip, std::vector<float>& scales, std::vector<uint8_t>& codes) {
    auto it = g_key_of.find(t->name);
    if (it == g_key_of.end() || h.K_op != h.K || h.K_op > KSEG) return false;
    const Acc& a = g_acc[it->second];
    if (a.K != h.K) return false;
    const std::vector<float> s = signs(h);
    std::vector<float> Wr((size_t)h.N * h.K_op);
    #pragma omp parallel for
    for (int r = 0; r < h.N; ++r) {
        std::vector<float> row;
        rotated_row(t, h, s, r, row);
        std::copy(row.begin(), row.end(), Wr.begin() + (size_t)r * h.K_op);
    }
    std::vector<float> sc;
    gptq::row_scales(Wr, h.N, h.K_op, clip, sc);
    std::vector<int8_t> c8((size_t)h.N * h.K_op);
    // a.blk is K (full H) or the Hadamard block (diagonal blocks of H; exact for them, since the rotation is
    // block-diagonal with the same blocks); either way rotate within the backend's Hadamard blocks h.hb
    if (h.K_op % h.hb != 0 || a.blk % h.hb != 0) return false;
    const int B = a.blk, nb = h.K_op / B;
    for (int b = 0; b < nb; ++b) {
        std::vector<double> Hb((size_t)B * B);
        for (int i = 0; i < B; ++i)
            for (int j = 0; j <= i; ++j) Hb[(size_t)i * B + j] = Hb[(size_t)j * B + i] = a.H[(size_t)b * B * B + (size_t)i * B + j];
        const std::vector<double> Hr = gptq::rotate(Hb, B, h.hb, s.data() + (size_t)b * B);
        std::vector<float> Wb((size_t)h.N * B);
        for (int r = 0; r < h.N; ++r) std::copy(Wr.begin() + (size_t)r * h.K_op + b * B, Wr.begin() + (size_t)r * h.K_op + (b + 1) * B, Wb.begin() + (size_t)r * B);
        std::vector<int8_t> cb;
        if (!gptq::quantize_fixed(Wb, h.N, B, Hr, sc, cb)) return false;
        for (int r = 0; r < h.N; ++r) std::copy(cb.begin() + (size_t)r * B, cb.begin() + (size_t)(r + 1) * B, c8.begin() + (size_t)r * h.K_op + b * B);
    }
    h.kseg = KSEG;   // one chunk: K_op <= 8192
    scales = sc;
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = (uint8_t)(((uint8_t)c8[2 * i] & 0x0F) | (((uint8_t)c8[2 * i + 1] & 0x0F) << 4));
    return true;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s weights.gguf out_dir --zero [--names a,b,...]\n", argv[0]);
        return 2;
    }
    const std::string out = argv[2], mode = argv[3];
    std::filesystem::create_directories(out);   // before the calibration, which takes half an hour
    std::set<std::string> names;
    const char *calib_model = nullptr, *calib_text = nullptr, *calib_inputs = nullptr, *target = argv[1];
    int chunks = 64;
    float clip = rknpu2_calibration::b_clip_factor();
    for (int i = 4; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--names") == 0) {
            std::stringstream ss(argv[i + 1]);
            for (std::string n; std::getline(ss, n, ',');) names.insert(n);
        }
        if (strcmp(argv[i], "--calib-model") == 0) calib_model = argv[i + 1];
        if (strcmp(argv[i], "--calib-text") == 0) calib_text = argv[i + 1];
        if (strcmp(argv[i], "--calib-inputs") == 0) calib_inputs = argv[i + 1];
        if (strcmp(argv[i], "--chunks") == 0) chunks = atoi(argv[i + 1]);
        if (strcmp(argv[i], "--clip") == 0) clip = (float)atof(argv[i + 1]);
        if (strcmp(argv[i], "--target") == 0) target = argv[i + 1];
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (mode == "--gptq") {
        if (!calib_model || !calib_text) { fprintf(stderr, "--gptq needs --calib-model and --calib-text\n"); return 2; }
        if (!calibrate(calib_model, calib_text, chunks, calib_inputs)) return 1;
    }
    if (mode != "--zero" && mode != "--rtn" && mode != "--gptq") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }

    ggml_context* ctx = nullptr;
    gguf_init_params gp = { false, &ctx };
    gguf_context* g = gguf_init_from_file(argv[1], gp);
    if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    ggml_context* tctx = ctx;
    if (strcmp(target, argv[1]) != 0) {
        gguf_init_params tp = { false, &tctx };
        if (!gguf_init_from_file(target, tp)) { fprintf(stderr, "cannot read %s\n", target); return 1; }
    }
    int written = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char* name = gguf_get_tensor_name(g, i);
        ggml_tensor* t = ggml_get_tensor(ctx, name);
        const bool pick = !names.empty() ? names.count(name) > 0
                        : mode == "--gptq" ? g_key_of.count(name) > 0
                        : (t->type == GGML_TYPE_Q4_0 && ggml_n_dims(t) == 2);
        if (!pick) continue;
        rknpu_w4_header h;
        h.K = (int32_t)t->ne[0];
        h.N = (int32_t)t->ne[1];
        h.K_op = rknpu2_calibration::hadamard_k_op(h.K);
        h.hb = rknpu2_calibration::hadamard_block_len(h.K);
        h.seed = rknpu_w4_sign_seed(name, h.K_op, shared_signs());
        const ggml_tensor* tt = ggml_get_tensor(tctx, name);
        if (!tt || tt->ne[0] != t->ne[0] || tt->ne[1] != t->ne[1]) { fprintf(stderr, "%s: not in %s with this shape\n", name, target); return 1; }
        h.data_hash = rknpu_w4_data_hash(tt->data, ggml_nbytes(tt));
        std::vector<float> scales;
        std::vector<uint8_t> codes((size_t)h.N * (h.K_op / 2), 0);
        if (mode == "--zero") {
            scales.assign(h.N, 1.0f);
        } else if (mode == "--gptq" && gptq_tensor(t, h, clip, scales, codes)) {
            // GPTQ codes
        } else {
            if (mode == "--gptq") printf("note: %s rounded (RTN), not GPTQ\n", name);
            h.kseg = KSEG;
            rtn(t, h, scales, codes);
        }
        if (!rknpu_w4_write(out + "/" + name + ".w4", h, scales, codes)) { fprintf(stderr, "write failed: %s\n", name); return 1; }
        ++written;
    }
    printf("%d files written to %s in %.0f s\n", written, out.c_str(),
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}
