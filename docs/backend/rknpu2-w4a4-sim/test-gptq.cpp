// Unit test of gptq.h (host only, no NPU):
//  (a) with an identity Hessian GPTQ has nothing to compensate: its codes equal round-to-nearest exactly
//  (b) with low-rank correlated activations (as in LLMs), GPTQ's output error on held-out samples is >= 20%
//      below round-to-nearest
// Build: g++ -O2 -fopenmp -std=c++17 docs/backend/rknpu2-w4a4-sim/test-gptq.cpp -o /tmp/test-gptq && /tmp/test-gptq
#include "gptq.h"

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
    return bad;
}
