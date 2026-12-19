// GLU (split form, as llama's FFNs build it): RKNPU backend vs CPU backend.
// GEGLU is Gemma's FFN activation and SWIGLU is LFM2/LFM3's (and Llama-style models'); both
// must be taken by the NPU backend itself (supports_op), and match the CPU within 1e-4.
// Hardware test: needs the board's NPU.
//
// Build on the board from the repo root:
//   g++ -O2 docs/backend/test-rknpu2-glu.cpp -I ggml/include -Lbuild/bin \
//       -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o test-rknpu2-glu
//   ulimit -n 65536 && ./test-rknpu2-glu
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_rknpu2_reg(void);

static std::vector<float> run(ggml_backend_t be, ggml_glu_op op, int ne0, int rows,
                              const std::vector<float>& av, const std::vector<float>& bv, bool* supported) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
    ggml_tensor* b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
    ggml_tensor* o = ggml_glu_split(ctx, a, b, op);
    *supported = ggml_backend_supports_op(be, o);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));
    std::vector<float> out(ggml_nelements(o), NAN);
    if (*supported) {
        ggml_backend_graph_compute(be, gf);
        ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t npu = ggml_backend_dev_init(ggml_backend_reg_dev_get(ggml_backend_rknpu2_reg(), 0), NULL);
    int bad = 0;
    for (ggml_glu_op op : { GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU })
    for (int ne0 : { 7680, 10240 })
    for (int rows : { 1, 64, 512 }) {
        // activations of an FFN's gate/up outputs: mostly within a few units, with tails past +-10
        std::mt19937 g(ne0 + rows); std::normal_distribution<float> d(0, 3);
        std::vector<float> av((size_t)ne0 * rows), bv(av.size());
        for (auto& x : av) x = d(g);
        for (auto& x : bv) x = d(g);
        bool sup_cpu = false, sup_npu = false;
        auto ref = run(cpu, op, ne0, rows, av, bv, &sup_cpu);
        auto got = run(npu, op, ne0, rows, av, bv, &sup_npu);
        double worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            // relative to the output's magnitude (scale ~1), absolute below 1
            const double e = fabs(ref[i] - got[i]) / std::max(1.0, fabs((double)ref[i]));
            if (!(e <= worst)) worst = e;   // NaN counts as worst
        }
        const bool ok = sup_npu && worst < 1e-4;
        bad += !ok;
        printf("%s ne0=%d rows=%d: max rel err %.3e %s\n", op == GGML_GLU_OP_GEGLU ? "GEGLU " : "SWIGLU", ne0, rows, worst,
               ok ? "OK" : (sup_npu ? "WRONG" : "NOT-ON-NPU"));
    }
    ggml_backend_free(npu);
    ggml_backend_free(cpu);
    return bad;
}
