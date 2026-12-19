// FFN block [gate, up, GLU, down] on W4A4 Q4_0 weights, the RKNPU backend's fused paths (rknpu_ffn_block,
// the GLU fused into up's dequant, the deferred gate) against the same graph with every fusion switched off,
// where the GLU runs as its own op (checked against the CPU by test-rknpu2-glu). The env switches are read once
// per process, so the comparison takes two runs:
//   RKNPU_FFN_BLOCK=0 RKNPU_FUSE_GLU=0 ./test-rknpu2-ffn write /tmp/ffn-ref.bin
//   ./test-rknpu2-ffn check /tmp/ffn-ref.bin        (prints one line per case ending in OK, exits non-zero on a miss)
// Cases: GEGLU (Gemma) and SWIGLU (LFM3) at 64 and 512 rows. Hardware test: needs the board's NPU.
//
// Build on the board from the repo root:
//   g++ -O2 docs/backend/test-rknpu2-ffn.cpp -I ggml/include -Lbuild/bin \
//       -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o test-rknpu2-ffn
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_rknpu2_reg(void);

static const int K = 2048, N = 7680;

static void set_q4(ggml_tensor* w, int seed) {
    std::mt19937 g(seed); std::normal_distribution<float> d(0, 0.02f);
    std::vector<float> f((size_t)w->ne[0] * w->ne[1]);
    for (auto& x : f) x = d(g);
    std::vector<uint8_t> q(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, f.data(), q.data(), 0, w->ne[1], w->ne[0], nullptr);
    ggml_backend_tensor_set(w, q.data(), 0, q.size());
}

static std::vector<float> run(ggml_backend_t npu, ggml_backend_buffer_type_t buft, ggml_glu_op op, int M) {
    ggml_init_params wp = { 4 * ggml_tensor_overhead(), NULL, true };
    ggml_context* wctx = ggml_init(wp);
    ggml_tensor* wg = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, K, N); ggml_set_name(wg, "blk.0.ffn_gate.weight");
    ggml_tensor* wu = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, K, N); ggml_set_name(wu, "blk.0.ffn_up.weight");
    ggml_tensor* wd = ggml_new_tensor_2d(wctx, GGML_TYPE_Q4_0, N, K); ggml_set_name(wd, "blk.0.ffn_down.weight");
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, buft);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    set_q4(wg, 1); set_q4(wu, 2); set_q4(wd, 3);

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor* g = ggml_mul_mat(ctx, wg, x);
    ggml_tensor* u = ggml_mul_mat(ctx, wu, x);
    ggml_tensor* h = ggml_glu_split(ctx, g, u, op);
    ggml_tensor* o = ggml_mul_mat(ctx, wd, h);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, npu);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    std::mt19937 rg(7 + M); std::normal_distribution<float> d(0, 1);
    std::vector<float> xv((size_t)K * M);
    for (auto& v : xv) v = d(rg);
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
    std::vector<float> out(ggml_nelements(o), NAN);
    bool sup = true;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) sup = sup && ggml_backend_supports_op(npu, ggml_graph_node(gf, i));
    if (sup) {
        ggml_backend_graph_compute(npu, gf);
        ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return out;
}

int main(int argc, char** argv) {
    if (argc != 3 || (strcmp(argv[1], "write") != 0 && strcmp(argv[1], "check") != 0)) {
        fprintf(stderr, "usage: %s write|check <ref.bin>\n", argv[0]);
        return 2;
    }
    const bool write = strcmp(argv[1], "write") == 0;
    ggml_backend_reg_t reg = ggml_backend_rknpu2_reg();
    ggml_backend_t npu = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), NULL);
    // the fused block path needs an OpenMP team (n_omp > 1), as under llama
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) set_threads(npu, 4);
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(npu);
    FILE* f = fopen(argv[2], write ? "wb" : "rb");
    if (!f) { perror(argv[2]); return 2; }
    int bad = 0;
    for (ggml_glu_op op : { GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU })
    for (int M : { 64, 512 }) {
        auto out = run(npu, buft, op, M);
        const char* name = op == GGML_GLU_OP_GEGLU ? "GEGLU " : "SWIGLU";
        if (write) {
            fwrite(out.data(), sizeof(float), out.size(), f);
            printf("%s M=%d: reference written\n", name, M);
            continue;
        }
        std::vector<float> ref(out.size());
        if (fread(ref.data(), sizeof(float), ref.size(), f) != ref.size()) { printf("%s M=%d: reference short\n", name, M); ++bad; continue; }
        double worst = 0, scale = 0;
        for (size_t i = 0; i < ref.size(); ++i) scale = std::max(scale, (double)fabs(ref[i]));
        for (size_t i = 0; i < ref.size(); ++i) {
            const double e = fabs((double)ref[i] - out[i]) / std::max(scale, 1e-6);
            if (!(e <= worst)) worst = e;   // NaN counts as worst
        }
        const bool ok = worst < 1e-3;
        bad += !ok;
        printf("%s M=%d: fused vs unfused max err %.3e of max |out| %.3e %s\n", name, M, worst, scale, ok ? "OK" : "WRONG");
    }
    fclose(f);
    ggml_backend_free(npu);
    return bad;
}
