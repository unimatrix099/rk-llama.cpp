// Writes precomputed W4A4 weight codes for the RKNPU2 backend (RKNPU_W4_CODES; format in
// ggml/src/ggml-rknpu2/rknpu2-w4-codes.h), one file per weight the backend would run on W4A4 (Q4_0 2D weights,
// or the names given).
//   gptq-w4 <weights.gguf> <out dir> --zero  [--names a,b,...]   all-zero codes (test: proves the codes are used)
//   gptq-w4 <weights.gguf> <out dir> --rtn   [--names a,b,...]   the backend's own rounding (test: bit identity)
// Build on the board from the repo root ($UP: an upstream CPU build for ggml/gguf):
//   g++ -O3 -march=native -fopenmp -std=c++17 docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp \
//       ggml/src/ggml-rknpu2/rknpu2-calibration.cpp ggml/src/ggml-rknpu2/rknpu2-quantization.cpp \
//       -Iggml/src/ggml-rknpu2 -Iggml/src -I$UP/ggml/include -L$UP/build/bin -lggml -lggml-base \
//       -Wl,-rpath,$UP/build/bin -o gptq-w4
#include "ggml.h"
#include "gguf.h"
#include "rknpu2-calibration.h"
#include "rknpu2-quantization.h"
#include "rknpu2-w4-codes.h"

#include <cstdlib>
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

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s weights.gguf out_dir --zero [--names a,b,...]\n", argv[0]);
        return 2;
    }
    const std::string out = argv[2], mode = argv[3];
    std::set<std::string> names;
    for (int i = 4; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--names") == 0) {
            std::stringstream ss(argv[i + 1]);
            for (std::string n; std::getline(ss, n, ',');) names.insert(n);
        }
    }
    if (mode != "--zero" && mode != "--rtn") { fprintf(stderr, "unknown mode %s\n", mode.c_str()); return 2; }

    ggml_context* ctx = nullptr;
    gguf_init_params gp = { false, &ctx };
    gguf_context* g = gguf_init_from_file(argv[1], gp);
    if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    int written = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char* name = gguf_get_tensor_name(g, i);
        ggml_tensor* t = ggml_get_tensor(ctx, name);
        const bool pick = names.empty() ? (t->type == GGML_TYPE_Q4_0 && ggml_n_dims(t) == 2) : names.count(name) > 0;
        if (!pick) continue;
        rknpu_w4_header h;
        h.K = (int32_t)t->ne[0];
        h.N = (int32_t)t->ne[1];
        h.K_op = rknpu2_calibration::hadamard_k_op(h.K);
        h.hb = rknpu2_calibration::hadamard_block_len(h.K);
        h.seed = rknpu_w4_sign_seed(name, h.K_op, shared_signs());
        std::vector<float> scales;
        std::vector<uint8_t> codes((size_t)h.N * (h.K_op / 2), 0);
        if (mode == "--zero") {
            scales.assign(h.N, 1.0f);
        } else {
            h.kseg = KSEG;
            rtn(t, h, scales, codes);
        }
        if (!rknpu_w4_write(out + "/" + name + ".w4", h, scales, codes)) { fprintf(stderr, "write failed: %s\n", name); return 1; }
        ++written;
    }
    printf("%d files written to %s\n", written, out.c_str());
    return 0;
}
