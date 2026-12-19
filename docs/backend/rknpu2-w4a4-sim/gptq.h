#pragma once
// GPTQ for the RKNPU2 W4A4 weight format: int4 codes in [-7, 7] with one fixed scale per row
// (clip * amax / 7, as the backend's per-channel rounding). Inputs are already in the rotated basis.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gptq {

static inline void row_scales(const std::vector<float>& W, int N, int K, float clip, std::vector<float>& scales) {
    scales.assign(N, 1.0f);
    for (int n = 0; n < N; ++n) {
        float amax = 0;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(W[(size_t)n * K + k]));
        scales[n] = amax == 0.0f ? 1.0f : clip * amax / 7.0f;
    }
}

static inline int8_t q4(double v, double scale) {
    return (int8_t)std::max(-7, std::min(7, (int)std::round(v / scale)));
}

// round to nearest (the reference GPTQ improves on)
static inline void rtn(const std::vector<float>& W, int N, int K, float clip, std::vector<int8_t>& codes, std::vector<float>& scales) {
    row_scales(W, N, K, clip, scales);
    codes.resize((size_t)N * K);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) codes[(size_t)n * K + k] = q4(W[(size_t)n * K + k], scales[n]);
}

// In-place Cholesky of an n x n SPD matrix: lower triangle becomes L (A = L L^T), upper is zeroed
static inline bool cholesky(std::vector<double>& A, int n) {
    for (int j = 0; j < n; ++j) {
        double d = A[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) d -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
        if (!(d > 0)) return false;
        d = std::sqrt(d);
        A[(size_t)j * n + j] = d;
        #pragma omp parallel for schedule(static)
        for (int i = j + 1; i < n; ++i) {
            const double* ai = &A[(size_t)i * n];
            const double* aj = &A[(size_t)j * n];
            double v = ai[j];
            for (int k = 0; k < j; ++k) v -= ai[k] * aj[k];
            A[(size_t)i * n + j] = v / d;
        }
    }
    for (int i = 0; i < n; ++i) std::fill(A.begin() + (size_t)i * n + i + 1, A.begin() + (size_t)(i + 1) * n, 0.0);
    return true;
}

// U upper-triangular with H^-1 = U^T U, H damped by 1% of its mean diagonal (dead diagonal entries -> 1)
static inline bool hinv_upper(std::vector<double> H, int n, std::vector<double>& U) {
    double mean = 0;
    for (int i = 0; i < n; ++i) mean += H[(size_t)i * n + i];
    mean = mean > 0 ? mean / n : 1.0;
    for (int i = 0; i < n; ++i) {
        double& d = H[(size_t)i * n + i];
        if (d == 0) d = 1;
        d += 0.01 * mean;
    }
    if (!cholesky(H, n)) return false;   // H = L L^T
    // columns of L^-1 (lower triangular), column j stored contiguously: C[j * n + i] = (L^-1)[i][j]
    std::vector<double> C((size_t)n * n, 0.0);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int j = 0; j < n; ++j) {
        double* x = &C[(size_t)j * n];
        x[j] = 1.0 / H[(size_t)j * n + j];
        for (int i = j + 1; i < n; ++i) {
            const double* li = &H[(size_t)i * n];
            double v = 0;
            for (int k = j; k < i; ++k) v += li[k] * x[k];
            x[i] = -v / li[i];
        }
    }
    // H^-1 = L^-T L^-1: [i][j] = sum_{k >= max(i,j)} (L^-1)[k][i] (L^-1)[k][j]
    std::vector<double> Hi((size_t)n * n);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            const double* ci = &C[(size_t)i * n];
            const double* cj = &C[(size_t)j * n];
            double v = 0;
            for (int k = i; k < n; ++k) v += ci[k] * cj[k];
            Hi[(size_t)i * n + j] = Hi[(size_t)j * n + i] = v;
        }
    if (!cholesky(Hi, n)) return false;   // H^-1 = M M^T, so U = M^T
    U.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) U[(size_t)i * n + j] = Hi[(size_t)j * n + i];
    return true;
}

// GPTQ (Frantar et al. 2022) with Hessian H = X^T X (K x K, row-major): columns in order 0..K-1, each
// column's rounding error pushed onto the later columns through U (H^-1 = U^T U); the per-row scales are
// fixed beforehand (row_scales), so the codes keep the backend's format. False if H is not positive definite.
// Same, with the per-row scales given (e.g. computed over a whole row while H covers one block of it)
static inline bool quantize_fixed(const std::vector<float>& W, int N, int K, const std::vector<double>& H,
                                  const std::vector<float>& scales, std::vector<int8_t>& codes) {
    std::vector<double> U;
    if (!hinv_upper(H, K, U)) return false;
    codes.resize((size_t)N * K);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int n = 0; n < N; ++n) {
        std::vector<double> w(W.begin() + (size_t)n * K, W.begin() + (size_t)(n + 1) * K);
        const double sc = scales[n];
        for (int k = 0; k < K; ++k) {
            const int8_t q = q4(w[k], sc);
            codes[(size_t)n * K + k] = q;
            const double* u = &U[(size_t)k * K];
            const double e = (w[k] - q * sc) / u[k];
            for (int j = k + 1; j < K; ++j) w[j] -= e * u[j];
        }
    }
    return true;
}

static inline bool quantize(const std::vector<float>& W, int N, int K, const std::vector<double>& H, float clip,
                            std::vector<int8_t>& codes, std::vector<float>& scales) {
    row_scales(W, N, K, clip, scales);
    return quantize_fixed(W, N, K, H, scales, codes);
}

// T H T^T for the backend's rotation T = block-diagonal FWHT (blocks of hb, unnormalized) times diag(s);
// H is K x K row-major (symmetric), K a multiple of hb
static inline std::vector<double> rotate(const std::vector<double>& H, int K, int hb, const float* s) {
    std::vector<double> M((size_t)K * K);
    for (int i = 0; i < K; ++i)
        for (int j = 0; j < K; ++j) M[(size_t)i * K + j] = H[(size_t)i * K + j] * s[i] * s[j];
    auto fwht_rows = [&](std::vector<double>& A) {   // every row: FWHT within each block of hb
        #pragma omp parallel for
        for (int i = 0; i < K; ++i) {
            double* d = &A[(size_t)i * K];
            for (int b0 = 0; b0 < K; b0 += hb)
                for (int h = 1; h < hb; h <<= 1)
                    for (int a = b0; a < b0 + hb; a += 2 * h)
                        for (int j = a; j < a + h; ++j) { const double x = d[j], y = d[j + h]; d[j] = x + y; d[j + h] = x - y; }
        }
    };
    fwht_rows(M);                                     // M T_b^T  (T_b symmetric)
    std::vector<double> R((size_t)K * K);
    for (int i = 0; i < K; ++i) for (int j = 0; j < K; ++j) R[(size_t)j * K + i] = M[(size_t)i * K + j];
    fwht_rows(R);                                     // T_b (S H S) T_b^T, symmetric
    return R;
}

}  // namespace gptq
