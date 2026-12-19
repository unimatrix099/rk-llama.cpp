// Unit test of gptq.h (host only, no NPU):
//  (a) with an identity Hessian GPTQ has nothing to compensate: its codes equal round-to-nearest exactly
//  (b) with low-rank correlated activations (as in LLMs), GPTQ's output error on held-out samples is >= 20%
//      below round-to-nearest
//  (c) gptq::rotate gives T H T^T for the backend's rotation T = block-diagonal FWHT(hb) diag(s), also when the
//      block is smaller than K and K is not a power of two (checked against an explicit T)
//  (d) rknpu_w4_read rejects a header whose sizes do not match the file, without allocating them
// Build: g++ -O2 -fopenmp -std=c++17 -Iggml/src/ggml-rknpu2 docs/backend/rknpu2-w4a4-sim/test-gptq.cpp -o /tmp/test-gptq && /tmp/test-gptq
#include "gptq.h"
#include "rknpu2-w4-codes.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double out_err(const std::vector<float>& X, int R, int K, const std::vector<float>& W, int N,
                      const std::vector<int8_t>& codes, const std::vector<float>& scales) {
    double num = 0, den = 0;
    for (int r = 0; r < R; ++r)
        for (int n = 0; n < N; ++n) {
            double y = 0, yq = 0;
            for (int k = 0; k < K; ++k) {
                y += (double)X[(size_t)r * K + k] * W[(size_t)n * K + k];
                yq += (double)X[(size_t)r * K + k] * codes[(size_t)n * K + k] * scales[n];
            }
            num += (y - yq) * (y - yq); den += y * y;
        }
    return std::sqrt(num / den);
}

int main() {
    const int K = 128, N = 64, R = 2000;
    std::mt19937 g(1);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> W((size_t)N * K);
    for (auto& w : W) w = nd(g);
    int bad = 0;

    // (a) identity Hessian
    {
        std::vector<double> H((size_t)K * K, 0.0);
        for (int i = 0; i < K; ++i) H[(size_t)i * K + i] = 1.0;
        std::vector<int8_t> cg, cr; std::vector<float> sg, sr;
        gptq::quantize(W, N, K, H, 0.93f, cg, sg);
        gptq::rtn(W, N, K, 0.93f, cr, sr);
        const bool same = cg == cr && sg == sr;
        printf("(a) identity Hessian: GPTQ codes %s round-to-nearest %s\n", same ? "equal" : "differ from", same ? "OK" : "WRONG");
        bad += !same;
    }
    // (b) correlated activations, as in LLMs: x = B z + noise with z of rank 16 (most energy in few directions);
    //     H from R calibration samples (R >> K, so not rank-deficient), error measured on R fresh samples
    {
        const int RK = 16;
        std::vector<float> B((size_t)K * RK);
        for (auto& b : B) b = nd(g);
        auto sample = [&](std::vector<float>& X) {
            X.resize((size_t)R * K);
            for (int r = 0; r < R; ++r) {
                float z[RK]; for (int j = 0; j < RK; ++j) z[j] = nd(g);
                for (int i = 0; i < K; ++i) {
                    double v = 0.1 * nd(g); for (int j = 0; j < RK; ++j) v += B[(size_t)i * RK + j] * z[j];
                    X[(size_t)r * K + i] = (float)v;
                }
            }
        };
        std::vector<float> Xc, Xe;
        sample(Xc); sample(Xe);
        std::vector<double> H((size_t)K * K, 0.0);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < K; ++j) H[(size_t)i * K + j] += (double)Xc[(size_t)r * K + i] * Xc[(size_t)r * K + j];
        std::vector<int8_t> cg, cr; std::vector<float> sg, sr;
        gptq::quantize(W, N, K, H, 0.93f, cg, sg);
        gptq::rtn(W, N, K, 0.93f, cr, sr);
        const double eg = out_err(Xe, R, K, W, N, cg, sg), er = out_err(Xe, R, K, W, N, cr, sr);
        const bool ok = eg <= 0.8 * er;
        printf("(b) correlated activations, held-out samples: output error GPTQ %.4f vs round-to-nearest %.4f %s\n", eg, er, ok ? "OK" : "WRONG");
        bad += !ok;
    }
    // (c) rotation of H
    for (auto kb : { std::pair<int, int>{256, 64}, {2560, 512}, {512, 512} }) {
        const int KK = kb.first, hb = kb.second;
        std::vector<float> sg(KK);
        for (auto& x : sg) x = nd(g) < 0 ? -1.0f : 1.0f;
        std::vector<double> H((size_t)KK * KK);
        for (int i = 0; i < KK; ++i) for (int j = 0; j <= i; ++j) H[(size_t)i * KK + j] = H[(size_t)j * KK + i] = nd(g);
        // explicit T: row r of T is the transform of the unit vector e_r, column-wise: T[:, k] = FWHT_block(s_k e_k)
        std::vector<double> T((size_t)KK * KK, 0.0);
        for (int k = 0; k < KK; ++k) {
            std::vector<double> e(KK, 0.0); e[k] = sg[k];
            const int b0 = (k / hb) * hb;
            for (int h = 1; h < hb; h <<= 1)
                for (int a = b0; a < b0 + hb; a += 2 * h)
                    for (int j = a; j < a + h; ++j) { const double x = e[j], y = e[j + h]; e[j] = x + y; e[j + h] = x - y; }
            for (int r = 0; r < KK; ++r) T[(size_t)r * KK + k] = e[r];
        }
        std::vector<double> TH((size_t)KK * KK, 0.0), ref((size_t)KK * KK, 0.0);
        for (int i = 0; i < KK; ++i) for (int k = 0; k < KK; ++k) { const double t = T[(size_t)i * KK + k]; if (t != 0) for (int j = 0; j < KK; ++j) TH[(size_t)i * KK + j] += t * H[(size_t)k * KK + j]; }
        for (int i = 0; i < KK; ++i) for (int k = 0; k < KK; ++k) { const double t = T[(size_t)i * KK + k]; if (t != 0) for (int j = 0; j < KK; ++j) ref[(size_t)j * KK + i] += TH[(size_t)j * KK + k] * t; }   // (T H T^T)[j][i] = sum_k (TH)[j][k] T[i][k]
        const std::vector<double> got = gptq::rotate(H, KK, hb, sg.data());
        double num = 0, den = 0;
        for (size_t i = 0; i < ref.size(); ++i) { num += (got[i] - ref[i]) * (got[i] - ref[i]); den += ref[i] * ref[i]; }
        const bool ok = got.size() == ref.size() && std::sqrt(num / den) < 1e-9;
        printf("(c) rotate K=%d block=%d: rel diff %.2e %s\n", KK, hb, std::sqrt(num / den), ok ? "OK" : "WRONG");
        bad += !ok;
    }
    // (d) a header claiming huge sizes: rejected, no allocation of those sizes, no throw
    {
        const char* path = "/tmp/test-gptq-huge.w4";
        rknpu_w4_header h; h.K = 4; h.K_op = (1 << 20) - 2; h.N = (1 << 24) - 1; h.hb = 4;
        FILE* f = fopen(path, "wb");
        fwrite(&h.magic, 4, 1, f); fwrite(&h.version, 4, 1, f); fwrite(&h.K, 4, 1, f); fwrite(&h.K_op, 4, 1, f);
        fwrite(&h.N, 4, 1, f); fwrite(&h.hb, 4, 1, f); fwrite(&h.kseg, 4, 1, f); fwrite(&h.seed, 8, 1, f); fwrite(&h.data_hash, 8, 1, f);
        const float z[16] = {}; fwrite(z, 4, 16, f);
        fclose(f);
        bool ok = false;
        try {
            rknpu_w4_header r; std::vector<float> sc; std::vector<uint8_t> co;
            ok = !rknpu_w4_read(path, r, sc, co) && co.capacity() == 0;
        } catch (...) { ok = false; }
        printf("(d) huge header rejected without allocating: %s\n", ok ? "OK" : "WRONG");
        bad += !ok;
        remove(path);
    }
    return bad;
}
