// W4A4 simulator: replays the RKNPU2 backend's INT4 scheme (W4A4_HADAMARD) on real activations
// (dump-acts.cpp) and real weights, and reports each variant's output error against the
// Q8_0 reference X * W8^T, next to the CPU Q4_0 error X * W4^T.
//
// The scheme, as in ggml-rknpu2.cpp / rknpu2-calibration.cpp / rknpu2-quantization.cpp:
//  - signs s (+-1, mt19937 seeded by FNV-1a of the tensor name), block Hadamard over blocks of
//    hb = largest power of two dividing K (natural mode), unnormalized FWHT: (Hx).(Hw) = hb x.w
//  - weights: dequantized from the GGUF (here the Q4_0 file), transformed, then int4 per output row
//    over the whole K segment: scale = 0.93 amax / 7, round half away, clamp +-7
//  - activations: transformed, int4 per row: scale = 0.9 amax / 7
//  - INT4 x INT4 accumulated by the NPU into INT16 (RKNN_INT4_MM_INT4_TO_INT16)
// Variants change one thing at a time (see main). Usage:
//   w4a4-sim <q8.gguf> <q4.gguf> <act dir> <weight name>...    -> CSV lines
//   CAL_DIRS=<dir>,...   GPTQ variants calibrated on those activation dumps (GPTQ_ONLY=1: only those)
//   CODES_DIRS=<dir>,... the error of stored code sets (RKNPU_W4_CODES format; CODES_ONLY=1: only those)
// Build: add -I<repo>/ggml/src/ggml-rknpu2 for rknpu2-w4-codes.h
#include "ggml.h"
#include "gguf.h"
#include "rknpu2-w4-codes.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

struct Mat { int rows = 0, K = 0; std::vector<float> v; float* row(int r) { return v.data() + (size_t)r * K; } };

static Mat load_weight(ggml_context* ctx, const char* name) {
    Mat m;
    ggml_tensor* t = ggml_get_tensor(ctx, name);
    if (!t) return m;
    m.K = (int)t->ne[0]; m.rows = (int)t->ne[1];
    m.v.resize((size_t)m.K * m.rows);
    const auto* tr = ggml_get_type_traits(t->type);
    #pragma omp parallel for
    for (int r = 0; r < m.rows; ++r) {
        const char* src = (const char*)t->data + (size_t)r * t->nb[1];
        if (t->type == GGML_TYPE_F32) memcpy(m.row(r), src, m.K * 4);
        else tr->to_float(src, m.row(r), m.K);
    }
    return m;
}

static Mat load_act(const std::string& path) {
    Mat m;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return m;
    int32_t k, r;
    if (fread(&k, 4, 1, f) != 1 || fread(&r, 4, 1, f) != 1) { fclose(f); return m; }
    m.K = k; m.rows = r; m.v.resize((size_t)k * r);
    if (fread(m.v.data(), 4, m.v.size(), f) != m.v.size()) m.rows = 0;
    fclose(f);
    return m;
}

static void fwht(float* d, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += 2 * h)
            for (int j = i; j < i + h; ++j) { float a = d[j], b = d[j + h]; d[j] = a + b; d[j + h] = a - b; }
}

struct Cfg {
    const char* label;
    int hmode = 1;          // 0 none, 1 natural block (largest pow2 divisor of K), 2 full (pad K to next pow2)
    float aclip = 0.9f, bclip = 0.93f;
    int seg = 0;            // K segment length for both scales (0 = whole K_op), as with K-segmented matmuls
    bool qa = true, qw = true;
    bool w_from_q8 = false; // quantize the Q8_0 weights instead of the Q4_0 file's
};

struct Res { double err = 0, err_sat = 0, err_wrap = 0, ovf = 0, maxacc = 0; };

static double rel_err(const std::vector<double>& y, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < y.size(); ++i) { const double d = y[i] - ref[i]; num += d * d; den += ref[i] * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-30));
}

static std::vector<double> matmul_fp(Mat& X, Mat& W) {
    std::vector<double> y((size_t)X.rows * W.rows);
    #pragma omp parallel for collapse(2)
    for (int r = 0; r < X.rows; ++r)
        for (int n = 0; n < W.rows; ++n) {
            const float* a = X.row(r); const float* b = W.row(n);
            double s = 0; for (int k = 0; k < X.K; ++k) s += (double)a[k] * b[k];
            y[(size_t)r * W.rows + n] = s;
        }
    return y;
}

// rows of M -> signed, block-transformed rows of length K_op
static Mat transform(Mat& M, const std::vector<float>& s, int K_op, int hb) {
    Mat T; T.rows = M.rows; T.K = K_op; T.v.assign((size_t)T.rows * K_op, 0.0f);
    #pragma omp parallel for
    for (int r = 0; r < M.rows; ++r) {
        float* d = T.row(r);
        for (int k = 0; k < M.K; ++k) d[k] = M.row(r)[k] * s[k];
        if (hb > 1) for (int o = 0; o < K_op; o += hb) fwht(d + o, hb);
    }
    return T;
}

// per row, per segment: int4 codes (or the fp values when q == false) and scales
static void quant(Mat& T, int seg, float clip, bool q, std::vector<int8_t>& codes, std::vector<float>& scales, int nseg) {
    codes.assign(T.v.size(), 0); scales.assign((size_t)T.rows * nseg, 1.0f);
    if (!q) return;
    #pragma omp parallel for
    for (int r = 0; r < T.rows; ++r)
        for (int g = 0; g < nseg; ++g) {
            const float* x = T.row(r) + g * seg;
            float amax = 0; for (int k = 0; k < seg; ++k) amax = std::max(amax, std::fabs(x[k]));
            const float sc = amax == 0 ? 1.0f : clip * amax / 7.0f;
            scales[(size_t)r * nseg + g] = sc;
            int8_t* c = codes.data() + (size_t)r * T.K + g * seg;
            for (int k = 0; k < seg; ++k) c[k] = (int8_t)std::max(-7, std::min(7, (int)std::round(x[k] / sc)));
        }
}

static Res run(Cfg c, const std::string& name, Mat& X, Mat& W4, Mat& W8, const std::vector<double>& ref) {
    Mat& W = c.w_from_q8 ? W8 : W4;
    const int K = X.K;
    int hb = 1, K_op = K;
    if (c.hmode == 1) { hb = K & -K; }
    if (c.hmode == 2) { hb = 1; while (hb < K) hb <<= 1; K_op = hb; }
    std::vector<float> s(K_op, 1.0f);
    if (c.hmode) {
        uint64_t seed = 1469598103934665603ull;
        for (char ch : name) seed = (seed ^ (uint8_t)ch) * 1099511628211ull;
        std::mt19937 gen((std::mt19937::result_type)seed);
        std::uniform_int_distribution<int> d(0, 1);
        for (int k = 0; k < K_op; ++k) s[k] = d(gen) == 0 ? -1.0f : 1.0f;
    }
    Mat XT = transform(X, s, K_op, hb), WT = transform(W, s, K_op, hb);
    const int seg = c.seg > 0 ? std::min(c.seg, K_op) : K_op, nseg = K_op / seg;
    std::vector<int8_t> ca, cw; std::vector<float> sa, sw;
    quant(XT, seg, c.aclip, c.qa, ca, sa, nseg);
    quant(WT, seg, c.bclip, c.qw, cw, sw, nseg);
    const int R = X.rows, N = W.rows;
    std::vector<double> y((size_t)R * N), ys(y.size()), yw(y.size());
    double ovf = 0, maxacc = 0;
    #pragma omp parallel for collapse(2) reduction(+:ovf) reduction(max:maxacc)
    for (int r = 0; r < R; ++r)
        for (int n = 0; n < N; ++n) {
            double acc = 0, accs = 0, accw = 0;
            for (int g = 0; g < nseg; ++g) {
                const size_t oa = (size_t)r * K_op + g * seg, ow = (size_t)n * K_op + g * seg;
                const double scl = (double)sa[(size_t)r * nseg + g] * sw[(size_t)n * nseg + g];
                if (c.qa && c.qw) {
                    int32_t a32 = 0;
                    for (int k = 0; k < seg; ++k) a32 += (int32_t)ca[oa + k] * cw[ow + k];
                    maxacc = std::max(maxacc, (double)std::abs(a32));
                    if (a32 > 32767 || a32 < -32768) ovf += 1;
                    acc += a32 * scl;
                    accs += std::max(-32768, std::min(32767, a32)) * scl;
                    accw += (double)(int16_t)a32 * scl;
                } else {
                    double f = 0;
                    for (int k = 0; k < seg; ++k) {
                        const double a = c.qa ? ca[oa + k] * (double)sa[(size_t)r * nseg + g] : XT.v[oa + k];
                        const double b = c.qw ? cw[ow + k] * (double)sw[(size_t)n * nseg + g] : WT.v[ow + k];
                        f += a * b;
                    }
                    acc += f; accs += f; accw += f;
                }
            }
            const size_t i = (size_t)r * N + n;
            y[i] = acc / hb; ys[i] = accs / hb; yw[i] = accw / hb;
        }
    Res res;
    res.err = rel_err(y, ref); res.err_sat = rel_err(ys, ref); res.err_wrap = rel_err(yw, ref);
    res.ovf = ovf / ((double)R * N * nseg); res.maxacc = maxacc;
    return res;
}


// ---------------------------------------------------------------------------------------------
// GPTQ (Frantar et al. 2022) for the NPU's format: the rotated weight rows are quantized to int4 with
// the per-row scale fixed beforehand (clip * amax / 7), column by column, each column's rounding error
// pushed onto the not-yet-quantized columns through the inverse Hessian of calibration activations
// (H = Xc^T Xc in the rotated basis). Only the rounding changes: the codes and scales keep the NPU's
// layout, so a GPTQ'd tensor runs on the unchanged INT4 matmul. K_op > 4096: block-diagonal H over the
// Hadamard blocks (cheaper; ignores cross-block correlation).
static bool cholesky(std::vector<double>& A, int n) {   // in place, lower triangle = L
    for (int j = 0; j < n; ++j) {
        double d = A[(size_t)j * n + j];
        for (int k = 0; k < j; ++k) d -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
        if (d <= 0) return false;
        d = std::sqrt(d); A[(size_t)j * n + j] = d;
        #pragma omp parallel for
        for (int i = j + 1; i < n; ++i) {
            double v = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k) v -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
            A[(size_t)i * n + j] = v / d;
        }
    }
    for (int i = 0; i < n; ++i) for (int j = i + 1; j < n; ++j) A[(size_t)i * n + j] = 0;
    return true;
}

// U (upper) with H^-1 = U^T U, for H n x n (damped)
static bool hinv_upper(std::vector<double> H, int n, std::vector<double>& U) {
    double mean = 0; for (int i = 0; i < n; ++i) mean += H[(size_t)i * n + i]; mean /= n;
    for (int i = 0; i < n; ++i) { if (H[(size_t)i * n + i] == 0) H[(size_t)i * n + i] = 1; H[(size_t)i * n + i] += 0.01 * mean; }
    if (!cholesky(H, n)) return false;                // H = L L^T
    std::vector<double> Li((size_t)n * n, 0.0);         // L^-1 (lower)
    for (int i = 0; i < n; ++i) {
        Li[(size_t)i * n + i] = 1.0 / H[(size_t)i * n + i];
        for (int j = 0; j < i; ++j) {
            double v = 0; for (int k = j; k < i; ++k) v += H[(size_t)i * n + k] * Li[(size_t)k * n + j];
            Li[(size_t)i * n + j] = -v / H[(size_t)i * n + i];
        }
    }
    std::vector<double> Hi((size_t)n * n);              // H^-1 = L^-T L^-1
    #pragma omp parallel for
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double v = 0; for (int k = i; k < n; ++k) v += Li[(size_t)k * n + i] * Li[(size_t)k * n + j];
            Hi[(size_t)i * n + j] = Hi[(size_t)j * n + i] = v;
        }
    // U upper with Hi = U^T U: U = L^T for the ordinary Cholesky Hi = L L^T
    if (!cholesky(Hi, n)) return false;
    U.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) for (int j = i; j < n; ++j) U[(size_t)i * n + j] = Hi[(size_t)j * n + i];
    return true;
}

// rotated weights WT (rows x K_op) -> GPTQ int4 codes (row-major) and per-row scales
static bool gptq_quant(const std::string& key, Mat& WT, Mat& XC, float clip, int blk, std::vector<int8_t>& codes, std::vector<float>& scales) {
    const int N = WT.rows, K = WT.K;
    codes.assign((size_t)N * K, 0); scales.assign(N, 1.0f);
    for (int r = 0; r < N; ++r) {
        float amax = 0; for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(WT.row(r)[k]));
        scales[r] = amax == 0 ? 1.0f : clip * amax / 7.0f;
    }
    std::vector<double> W((size_t)N * K);
    for (size_t i = 0; i < W.size(); ++i) W[i] = WT.v[i];
    for (int b0 = 0; b0 < K; b0 += blk) {
        const int n = std::min(blk, K - b0);
        static std::map<std::pair<std::string, int>, std::vector<double>> u_cache;   // per tensor and block
        std::vector<double>& U = u_cache[{key, b0}];
        if (U.empty()) {
        std::vector<double> H((size_t)n * n, 0.0);
        #pragma omp parallel for
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                double v = 0; for (int r = 0; r < XC.rows; ++r) v += (double)XC.row(r)[b0 + i] * XC.row(r)[b0 + j];
                H[(size_t)i * n + j] = H[(size_t)j * n + i] = v;
            }
        if (!hinv_upper(H, n, U)) return false;
        }
        #pragma omp parallel for
        for (int r = 0; r < N; ++r) {
            double* w = W.data() + (size_t)r * K + b0;
            const double sc = scales[r];
            for (int k = 0; k < n; ++k) {
                const int q = std::max(-7, std::min(7, (int)std::round(w[k] / sc)));
                codes[(size_t)r * K + b0 + k] = (int8_t)q;
                const double e = (w[k] - q * sc) / U[(size_t)k * n + k];
                for (int j = k + 1; j < n; ++j) w[j] -= e * U[(size_t)k * n + j];
            }
        }
    }
    return true;
}

static Mat load_cal(const std::string& name) {
    Mat all;
    const char* dirs = std::getenv("CAL_DIRS");
    if (!dirs) return all;
    std::string d = dirs;
    size_t p = 0;
    while (p <= d.size()) {
        size_t q = d.find(',', p); if (q == std::string::npos) q = d.size();
        Mat m = load_act(d.substr(p, q - p) + "/" + name + ".act");
        if (m.rows) { if (!all.rows) all.K = m.K; all.v.insert(all.v.end(), m.v.begin(), m.v.end()); all.rows += m.rows; }
        p = q + 1;
    }
    return all;
}

// error of GPTQ'd weights (from W) against ref on the eval activations X; qa: activations int4 (cur) or fp
static double gptq_err(const std::string& name, Mat& X, Mat& XC, Mat& W, const std::vector<double>& ref, float aclip, float bclip, bool qa) {
    const int K = X.K, hb = K & -K;
    std::vector<float> s(K);
    uint64_t seed = 1469598103934665603ull;
    for (char ch : name) seed = (seed ^ (uint8_t)ch) * 1099511628211ull;
    std::mt19937 gen((std::mt19937::result_type)seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (int k = 0; k < K; ++k) s[k] = d(gen) == 0 ? -1.0f : 1.0f;
    Mat XT = transform(X, s, K, hb), WT = transform(W, s, K, hb), CT = transform(XC, s, K, hb);
    std::vector<int8_t> cw, ca; std::vector<float> sw, sa;
    if (!gptq_quant(name, WT, CT, bclip, K > 4096 ? hb : K, cw, sw)) return -1;
    quant(XT, K, aclip, qa, ca, sa, 1);
    const int R = X.rows, N = W.rows;
    std::vector<double> y((size_t)R * N);
    #pragma omp parallel for collapse(2)
    for (int r = 0; r < R; ++r)
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += (qa ? ca[(size_t)r * K + k] * (double)sa[r] : XT.v[(size_t)r * K + k]) * cw[(size_t)n * K + k];
            y[(size_t)r * N + n] = acc * sw[n] / hb;
        }
    return rel_err(y, ref);
}


// error of a stored code set (RKNPU_W4_CODES format) on the eval activations, with the backend's activation
// path: signs from the file's seed, block Hadamard, int4 per row per K chunk (clip 0.9), scales applied per chunk
static double codes_err(const std::string& dir, const std::string& name, Mat& X, const std::vector<double>& ref) {
    rknpu_w4_header h; std::vector<float> wsc; std::vector<uint8_t> wc;
    if (!rknpu_w4_read(dir + "/" + name + ".w4", h, wsc, wc) || h.K != X.K) return -1;
    std::vector<float> s(h.K_op, 1.0f);
    std::mt19937 gen((std::mt19937::result_type)h.seed);
    std::uniform_int_distribution<int> d(0, 1);
    for (int k = 0; k < h.K_op; ++k) s[k] = d(gen) == 0 ? -1.0f : 1.0f;
    Mat XT = transform(X, s, h.K_op, h.hb);
    const int seg = h.kseg > 0 ? h.kseg : h.K_op, nseg = (h.K_op + seg - 1) / seg;
    std::vector<int8_t> ca(XT.v.size()); std::vector<float> sa((size_t)X.rows * nseg);
    for (int r = 0; r < X.rows; ++r)
        for (int g = 0; g < nseg; ++g) {
            const int off = g * seg, len = std::min(seg, h.K_op - off);
            const float* x = XT.row(r) + off;
            float amax = 0; for (int k = 0; k < len; ++k) amax = std::max(amax, std::fabs(x[k]));
            const float sc = amax == 0 ? 1.0f : 0.9f * amax / 7.0f;
            sa[(size_t)r * nseg + g] = sc;
            for (int k = 0; k < len; ++k) ca[(size_t)r * h.K_op + off + k] = (int8_t)std::max(-7, std::min(7, (int)std::round(x[k] / sc)));
        }
    std::vector<int8_t> cw((size_t)h.N * h.K_op);
    for (size_t i = 0; i < wc.size(); ++i) { cw[2 * i] = (int8_t)(wc[i] << 4) >> 4; cw[2 * i + 1] = (int8_t)wc[i] >> 4; }
    const int R = X.rows, N = h.N;
    std::vector<double> y((size_t)R * N);
    #pragma omp parallel for collapse(2)
    for (int r = 0; r < R; ++r)
        for (int n = 0; n < N; ++n) {
            double acc = 0;
            for (int g = 0; g < nseg; ++g) {
                const int off = g * seg, len = std::min(seg, h.K_op - off);
                int32_t a32 = 0;
                for (int k = 0; k < len; ++k) a32 += (int32_t)ca[(size_t)r * h.K_op + off + k] * cw[(size_t)n * h.K_op + off + k];
                const float wscale = wsc[(size_t)(h.kseg > 0 ? g : 0) * N + n];
                acc += (double)std::max(-32768, std::min(32767, a32)) * sa[(size_t)r * nseg + g] * wscale;
            }
            y[(size_t)r * N + n] = acc / h.hb;
        }
    return rel_err(y, ref);
}

int main(int argc, char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: %s q8.gguf q4.gguf act_dir name...\n", argv[0]); return 2; }
    ggml_context *c8 = nullptr, *c4 = nullptr;
    gguf_init_params p8 = { false, &c8 }, p4 = { false, &c4 };
    gguf_context* g8 = gguf_init_from_file(argv[1], p8);
    gguf_context* g4 = gguf_init_from_file(argv[2], p4);
    if (!g8 || !g4) { fprintf(stderr, "gguf load failed\n"); return 1; }
    std::vector<Cfg> cfgs;
    auto add = [&](Cfg c) { cfgs.push_back(c); };
    { Cfg c; c.label = "cur"; add(c); }
    { Cfg c; c.label = "w4only"; c.qa = false; add(c); }
    { Cfg c; c.label = "a4only"; c.qw = false; add(c); }
    { Cfg c; c.label = "noH"; c.hmode = 0; add(c); }
    { Cfg c; c.label = "fullH"; c.hmode = 2; add(c); }
    { Cfg c; c.label = "seg512"; c.seg = 512; add(c); }
    { Cfg c; c.label = "seg256"; c.seg = 256; add(c); }
    { Cfg c; c.label = "seg128"; c.seg = 128; add(c); }
    { Cfg c; c.label = "aclip0.8"; c.aclip = 0.8f; add(c); }
    { Cfg c; c.label = "aclip1.0"; c.aclip = 1.0f; add(c); }
    { Cfg c; c.label = "bclip0.85"; c.bclip = 0.85f; add(c); }
    { Cfg c; c.label = "bclip1.0"; c.bclip = 1.0f; add(c); }
    { Cfg c; c.label = "w_from_q8"; c.w_from_q8 = true; add(c); }
    { Cfg c; c.label = "seg64"; c.seg = 64; add(c); }
    { Cfg c; c.label = "seg32"; c.seg = 32; add(c); }
    { Cfg c; c.label = "w4only_seg32"; c.qa = false; c.seg = 32; add(c); }
    { Cfg c; c.label = "a4only_seg32"; c.qw = false; c.seg = 32; add(c); }
    { Cfg c; c.label = "seg128_clips"; c.seg = 128; c.aclip = 0.8f; c.bclip = 0.85f; add(c); }
    printf("name,K,N,variant,err,err_sat,err_wrap,ovf_frac,max_acc\n");
    for (int i = 4; i < argc; ++i) {
        const std::string name = argv[i];
        Mat X = load_act(std::string(argv[3]) + "/" + name + ".act");
        Mat W8 = load_weight(c8, name.c_str()), W4 = load_weight(c4, name.c_str());
        if (!X.rows || !W8.rows || !W4.rows || X.K != W8.K || W4.K != W8.K) { fprintf(stderr, "skip %s\n", name.c_str()); continue; }
        const std::vector<double> ref = matmul_fp(X, W8);
        const double e4 = rel_err(matmul_fp(X, W4), ref);
        printf("%s,%d,%d,cpu_q4,%.5f,,,,\n", name.c_str(), X.K, W8.rows, e4);
        if (const char* cd = std::getenv("CODES_DIRS")) {
            std::string d = cd;
            for (size_t p = 0; p <= d.size();) {
                size_t q = d.find(',', p); if (q == std::string::npos) q = d.size();
                const std::string dir = d.substr(p, q - p);
                printf("%s,%d,%d,codes:%s,%.5f,,,,\n", name.c_str(), X.K, W8.rows, dir.c_str(), codes_err(dir, name, X, ref));
                p = q + 1;
            }
            fflush(stdout);
            if (std::getenv("CODES_ONLY")) continue;
        }
        if (std::getenv("CAL_DIRS")) {
            Mat XC = load_cal(name);
            if (XC.rows) {
                for (float bc : {0.93f, 1.0f}) {
                    printf("%s,%d,%d,gptq_b%.2f,%.5f,,,,\n", name.c_str(), X.K, W8.rows, bc, gptq_err(name, X, XC, W4, ref, 0.9f, bc, true));
                    printf("%s,%d,%d,gptq_w4only_b%.2f,%.5f,,,,\n", name.c_str(), X.K, W8.rows, bc, gptq_err(name, X, XC, W4, ref, 0.9f, bc, false));
                    printf("%s,%d,%d,gptq_q8_b%.2f,%.5f,,,,\n", name.c_str(), X.K, W8.rows, bc, gptq_err(name, X, XC, W8, ref, 0.9f, bc, true));
                    fflush(stdout);
                }
            }
            if (std::getenv("GPTQ_ONLY")) continue;
        }
        for (auto& c : cfgs) {
            Res r = run(c, name, X, W4, W8, ref);
            printf("%s,%d,%d,%s,%.5f,%.5f,%.5f,%.3g,%.0f\n", name.c_str(), X.K, W8.rows, c.label, r.err, r.err_sat, r.err_wrap, r.ovf, r.maxacc);
            fflush(stdout);
        }
    }
    return 0;
}
