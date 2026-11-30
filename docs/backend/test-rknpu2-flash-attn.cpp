// FLASH_ATTN_EXT: RKNPU backend vs CPU backend at Gemma-4 E4B and LFM3 shapes
// (head dim 256, 8 query heads on 2 KV heads, causal mask, softcap, 1-2
// sequences, two rounds). Hardware test: needs the board's NPU. Caught the P*V-all-zeros
// bug of the first NPU attention version (B re-bind, decode research #1e).
//
// Build on the board from the repo root:
//   g++ -O2 docs/backend/test-rknpu2-flash-attn.cpp -I ggml/include -Lbuild/bin \
//       -lggml -lggml-base -lggml-cpu -lggml-rknpu2 -Wl,-rpath,$PWD/build/bin -o test-rknpu2-flash-attn
//   ulimit -n 65536 && ./test-rknpu2-flash-attn
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <array>
extern "C" ggml_backend_reg_t ggml_backend_rknpu2_reg(void);

static std::vector<float> run(ggml_backend_t be, int DK, int nq, int nh, int nkvh, int nkv, int nseq, bool use_mask, float softcap,
                              const std::vector<float>& qv, const std::vector<ggml_fp16_t>& kv, const std::vector<ggml_fp16_t>& vv, const std::vector<ggml_fp16_t>& mv, bool* supported = nullptr) {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, nq, nh, nseq);
    ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, nkv, nkvh, nseq);
    ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, nkv, nkvh, nseq);
    ggml_tensor* m = use_mask ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, GGML_PAD(nq, 1), 1, nseq) : nullptr;
    ggml_tensor* o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float)DK), 0.0f, softcap);
    // the NPU path must take the op itself: an op it rejects would not be a test of the NPU
    if (supported) *supported = ggml_backend_supports_op(be, o);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, vv.data(), 0, ggml_nbytes(v));
    if (m) ggml_backend_tensor_set(m, mv.data(), 0, ggml_nbytes(m));
    ggml_backend_graph_compute(be, gf);
    std::vector<float> out(ggml_nelements(o));
    ggml_backend_tensor_get(o, out.data(), 0, ggml_nbytes(o));
    ggml_backend_buffer_free(buf); ggml_free(ctx);
    return out;
}

// kv_rows (ggml_flash_attn_ext_rows): mask column i reads K/V row kv_rows[i], not row i. Upstream builds it
// for several sequences in one unified cache (hellaswag/winogrande scoring, parallel server slots). The NPU
// path reads rows 0..n_kv-1 directly, so it must either decline the op or get it right.
static int kv_rows_case(ggml_backend_t cpu, ggml_backend_t npu) {
    const int DK = 128, nh = 16, nkvh = 4, nq = 64, nrows = 512, nkv = 256;
    std::mt19937 g(5); std::normal_distribution<float> d(0, 1);
    std::vector<float> qv((size_t)DK * nq * nh);
    std::vector<ggml_fp16_t> kv((size_t)DK * nrows * nkvh), vv(kv.size()), mv((size_t)nkv * nq);
    std::vector<int32_t> rows(nkv);
    for (auto& x : qv) x = d(g);
    for (auto& x : kv) x = ggml_fp32_to_fp16(d(g));
    for (auto& x : vv) x = ggml_fp32_to_fp16(d(g));
    for (int i = 0; i < nkv; ++i) rows[i] = (i * 37 + 11) % nrows;   // a scattered subset of the cache
    for (int i = 0; i < nq; ++i) for (int j = 0; j < nkv; ++j) mv[(size_t)i * nkv + j] = ggml_fp32_to_fp16(j <= i + nkv - nq ? 0.0f : -INFINITY);
    std::vector<float> out[2]; bool sup[2];
    ggml_backend_t be[2] = { cpu, npu };
    for (int b = 0; b < 2; ++b) {
        ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), NULL, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, nq, nh, 1);
        ggml_tensor* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, nrows, nkvh, 1);
        ggml_tensor* v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, nrows, nkvh, 1);
        ggml_tensor* m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nkv, nq, 1, 1);
        ggml_tensor* r = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, nkv, 1);
        ggml_tensor* o = ggml_flash_attn_ext_rows(ctx, q, k, v, m, r, 1.0f / sqrtf((float)DK), 0.0f, 0.0f);
        sup[b] = ggml_backend_supports_op(be[b], o);
        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be[b]);
        ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
        ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
        ggml_backend_tensor_set(v, vv.data(), 0, ggml_nbytes(v));
        ggml_backend_tensor_set(m, mv.data(), 0, ggml_nbytes(m));
        ggml_backend_tensor_set(r, rows.data(), 0, ggml_nbytes(r));
        out[b].assign(ggml_nelements(o), 0.0f);
        if (sup[b]) { ggml_backend_graph_compute(be[b], gf); ggml_backend_tensor_get(o, out[b].data(), 0, ggml_nbytes(o)); }
        ggml_backend_buffer_free(buf); ggml_free(ctx);
    }
    double worst = 0;
    for (size_t i = 0; i < out[0].size(); ++i) worst = std::max(worst, (double)fabsf(out[0][i] - out[1][i]));
    const bool ok = !sup[1] || worst < 2e-2;
    printf("kv_rows DK=%d nh=%d/%d nq=%d nkv=%d of %d rows: %s %s\n", DK, nh, nkvh, nq, nkv, nrows,
           sup[1] ? "on NPU" : "declined by NPU", ok ? "OK" : "WRONG");
    return !ok;
}

// LFM3 prefill near the 32k limit: global-attention ops (n_kv grows by one ubatch each step) with a
// sliding-window op between them, as LFM3's layer order gives (globals 1-2 attention ops apart, not
// Gemma's 6). The backend's context cache must free the previous ubatch's 32k shape before it allocates
// the next one; two of them do not fit the NPU's IOMMU domain. Only the last call is checked against the CPU.
static int kv_growth_case(ggml_backend_t cpu, ggml_backend_t npu) {
    const int DK = 128, nh = 16, nkvh = 4, nq = 512;
    // ballast: the packed weights of LFM3-1.7B Q8_0 (~1.7 GB) share the IOMMU domain with the attention contexts
    ggml_init_params wp = { 8 * ggml_tensor_overhead(), NULL, true };
    ggml_context* wctx = ggml_init(wp);
    for (int i = 0; i < 8; ++i) {
        ggml_tensor* w = ggml_new_tensor_2d(wctx, GGML_TYPE_Q8_0, 4096, 53248);
        ggml_format_name(w, "blk.%d.ffn_up.weight", i);
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, ggml_backend_get_default_buffer_type(npu));
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
        std::vector<uint8_t> zero(ggml_nbytes(ggml_get_first_tensor(wctx)), 0);
        for (ggml_tensor* w = ggml_get_first_tensor(wctx); w; w = ggml_get_next_tensor(wctx, w)) ggml_backend_tensor_set(w, zero.data(), 0, zero.size());
    }
    // {n_kv, swa}: one 512-token ubatch after another, a global op and a sliding-window op per ubatch
    std::vector<std::array<int, 2>> seq;
    for (int n = 512; n <= 32768; n += 512) { seq.push_back({n, 0}); if (n < 32768) seq.push_back({std::min(n, 768), 256}); }
    std::vector<float> a, b;
    bool sup = false;
    for (size_t s = 0; s < seq.size(); ++s) {
        const int nkv = seq[s][0], swa = seq[s][1];
        std::mt19937 g(5 + s); std::normal_distribution<float> d(0, 1);
        std::vector<float> qv((size_t)DK * nq * nh);
        std::vector<ggml_fp16_t> kv((size_t)DK * nkv * nkvh), vv(kv.size()), mv((size_t)nkv * nq);
        for (auto& x : qv) x = d(g);
        for (auto& x : kv) x = ggml_fp32_to_fp16(d(g));
        for (auto& x : vv) x = ggml_fp32_to_fp16(d(g));
        for (int i = 0; i < nq; ++i) for (int j = 0; j < nkv; ++j) {
            const int p = i + (nkv - nq);
            mv[(size_t)i * nkv + j] = ggml_fp32_to_fp16(j <= p && (swa == 0 || j > p - swa) ? 0.0f : -INFINITY);
        }
        b = run(npu, DK, nq, nh, nkvh, nkv, 1, true, 0.0f, qv, kv, vv, mv, &sup);
        if (s + 1 == seq.size()) a = run(cpu, DK, nq, nh, nkvh, nkv, 1, true, 0.0f, qv, kv, vv, mv);
    }
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, (double)fabs(a[i] - b[i]));
    const bool ok = sup && worst < 2e-2;
    printf("kv growth to 32768 (global/SWA interleaved, 1.7 GB weights resident): max abs err %.3e %s\n", worst, ok ? "OK" : (sup ? "WRONG" : "NOT-ON-NPU"));
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    return !ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_reg_t reg = ggml_backend_rknpu2_reg();
    ggml_backend_t npu = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), NULL);
    int bad = 0;
    // Gemma-4 E4B: head dim 256, 8 query heads on 2 KV heads. LFM3: head dim 128, 16 on 4;
    // swa > 0 masks keys more than swa-1 positions back (sliding window), and rot > 0 rotates the
    // mask columns, as when the KV cells of a full SWA ring are not in position order
    // br > 0: br branches sharing a prefix in one KV stream (hellaswag/winogrande scoring, parallel
    // slots of a unified cache): the queries of branch b see the prefix and branch b's own keys only, so
    // their visible keys are not one contiguous range
    struct { int DK, nh, nkvh, nq, nkv, nseq; bool mask; float softcap; int swa, rot, br = 0; } cases[] = {
        {256, 8, 2, 64, 256, 1, false, 0.0f, 0, 0}, {256, 8, 2, 64, 256, 1, true, 0.0f, 0, 0}, {256, 8, 2, 64, 256, 1, true, 30.0f, 0, 0},
        {256, 8, 2, 64, 256, 2, true, 0.0f, 0, 0}, {256, 8, 2, 512, 512, 1, true, 0.0f, 0, 0}, {256, 8, 2, 512, 512, 4, true, 0.0f, 0, 0},
        {128, 16, 4, 64, 256, 1, true, 0.0f, 0, 0}, {128, 16, 4, 256, 256, 1, true, 0.0f, 0, 0}, {128, 16, 4, 512, 512, 2, true, 0.0f, 0, 0},
        {128, 16, 4, 64, 512, 1, true, 0.0f, 256, 0}, {128, 16, 4, 64, 512, 1, true, 0.0f, 256, 100},
        {128, 16, 4, 128, 512, 1, true, 0.0f, 0, 0, 4}, {256, 8, 2, 128, 512, 1, true, 0.0f, 0, 0, 4},
        {128, 16, 4, 77, 256, 1, true, 0.0f, 0, 0, 0}, {128, 16, 4, 333, 512, 1, true, 0.0f, 0, 0, 3},
        {128, 16, 4, 45, 512, 1, true, 0.0f, 0, 0, 5},
    };
    // two rounds with different data: the second reuses the backend's warm
    // attention contexts, so state left in them from earlier calls shows up
    for (int round = 0; round < 2; ++round)
    for (auto& c : cases) {
        const int DK = c.DK, nh = c.nh, nkvh = c.nkvh;
        std::mt19937 g(11 + 1000 * round); std::normal_distribution<float> d(0, 1);
        std::vector<float> qv((size_t)DK * c.nq * nh * c.nseq);
        std::vector<ggml_fp16_t> kv((size_t)DK * c.nkv * nkvh * c.nseq), vv(kv.size());
        for (auto& x : qv) x = d(g);
        for (auto& x : kv) x = ggml_fp32_to_fp16(d(g));
        for (auto& x : vv) x = ggml_fp32_to_fp16(d(g));
        const int nqp = GGML_PAD(c.nq, 1);
        std::vector<ggml_fp16_t> mv((size_t)c.nkv * nqp * c.nseq);
        for (int s = 0; s < c.nseq; ++s) for (int i = 0; i < nqp; ++i) for (int j = 0; j < c.nkv; ++j) {
            const int p = i + (c.nkv - c.nq);   // query position; key j sits at position j before the rotation
            bool vis = j <= p && (c.swa == 0 || j > p - c.swa);
            if (c.br > 0) {   // keys: prefix [0, P), then br branches of L keys; queries: the branches' rows
                const int L = c.nq / c.br, P = c.nkv - c.nq, b = i / L, pi = i % L;
                vis = j < P || (j >= P + b * L && j <= P + b * L + pi);
            }
            mv[((size_t)s * nqp + i) * c.nkv + (j + c.rot) % c.nkv] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
        }
        auto a = run(cpu, DK, c.nq, nh, nkvh, c.nkv, c.nseq, c.mask, c.softcap, qv, kv, vv, mv);
        bool sup = false;
        auto b = run(npu, DK, c.nq, nh, nkvh, c.nkv, c.nseq, c.mask, c.softcap, qv, kv, vv, mv, &sup);
        double worst = 0; size_t wi = 0;
        for (size_t i = 0; i < a.size(); ++i) { double e = fabs(a[i] - b[i]); if (e > worst) { worst = e; wi = i; } }
        const bool ok = sup && worst < 2e-2;
        bad += !ok;
        printf("round %d DK=%d nh=%d/%d swa=%d rot=%d nq=%d nkv=%d nseq=%d mask=%d softcap=%g: max abs err %.3e at %zu (cpu %g npu %g) %s\n",
               round, DK, nh, nkvh, c.swa, c.rot, c.nq, c.nkv, c.nseq, c.mask, c.softcap, worst, wi, a[wi], b[wi], ok ? "OK" : (sup ? "WRONG" : "NOT-ON-NPU"));
    }
    bad += kv_rows_case(cpu, npu);
    bad += kv_growth_case(cpu, npu);
    return bad;
}
