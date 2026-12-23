"""RKNPU_CPU_NAMES=<regular expression>: W8A8 products of the weights it names are computed on the CPU, not the NPU.

The arithmetic is the NPU path's own: the same rotated int8 weights with a scale per output channel, the same
rotation, per-row scale and int8 rounding of the activations, an exact int32 sum (SDOT here), and the same
de-quantization, so the result is bit-identical to the NPU's. It is for small matrices applied to many rows (Haru's
codec: 32x128 on 3,200 rows), where the NPU job is all hand-over and no memory reading, and it frees the NPU for
the products that are bound by memory bandwidth.

Needs a W8A8 Hadamard pipeline with per-channel scales and one K segment for the weight.

usage: patch_cpu_w8a8.py <ggml-rknpu2>/ggml-rknpu2.cpp
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "RKNPU_CPU_NAMES" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


# the kernel
rep("static rknpu_profile g_rknpu_profile;", '''static rknpu_profile g_rknpu_profile;

// RKNPU_CPU_NAMES: whether the weight `name` computes on the CPU
static bool rknpu_cpu_name(const char* name) {
    static const char* env = std::getenv("RKNPU_CPU_NAMES");
    if (!env || !*env || !name) return false;
    static const std::regex pattern(env);
    return std::regex_search(name, pattern);
}

// c[r][n] = sum over k of a[r][k] * b[n][k] for `rows` (1 or 2) activation rows a (K int8 each, K a multiple of 16)
// and the N weight rows b; c rows are c_stride apart. Exact int32 sums.
#if defined(__aarch64__)
__attribute__((target("+dotprod")))
#endif
static void rknpu_cpu_gemm_s8(const int8_t* a, int rows, const int8_t* b, int K, int N, int32_t* c, size_t c_stride) {
    int n = 0;
#if defined(__aarch64__)
    const int8_t* a0 = a;
    const int8_t* a1 = a + K;
    if (rows == 2) {
        for (; n + 4 <= N; n += 4) {
            const int8_t *b0 = b + (size_t)n * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            int32x4_t s00 = vdupq_n_s32(0), s01 = s00, s02 = s00, s03 = s00, s10 = s00, s11 = s00, s12 = s00, s13 = s00;
            for (int k = 0; k < K; k += 16) {
                const int8x16_t va0 = vld1q_s8(a0 + k), va1 = vld1q_s8(a1 + k);
                const int8x16_t vb0 = vld1q_s8(b0 + k), vb1 = vld1q_s8(b1 + k), vb2 = vld1q_s8(b2 + k), vb3 = vld1q_s8(b3 + k);
                s00 = vdotq_s32(s00, va0, vb0); s01 = vdotq_s32(s01, va0, vb1);
                s02 = vdotq_s32(s02, va0, vb2); s03 = vdotq_s32(s03, va0, vb3);
                s10 = vdotq_s32(s10, va1, vb0); s11 = vdotq_s32(s11, va1, vb1);
                s12 = vdotq_s32(s12, va1, vb2); s13 = vdotq_s32(s13, va1, vb3);
            }
            c[n] = vaddvq_s32(s00); c[n + 1] = vaddvq_s32(s01); c[n + 2] = vaddvq_s32(s02); c[n + 3] = vaddvq_s32(s03);
            c[c_stride + n] = vaddvq_s32(s10); c[c_stride + n + 1] = vaddvq_s32(s11);
            c[c_stride + n + 2] = vaddvq_s32(s12); c[c_stride + n + 3] = vaddvq_s32(s13);
        }
    } else {
        for (; n + 4 <= N; n += 4) {
            const int8_t *b0 = b + (size_t)n * K, *b1 = b0 + K, *b2 = b1 + K, *b3 = b2 + K;
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            for (int k = 0; k < K; k += 16) {
                const int8x16_t va = vld1q_s8(a0 + k);
                s0 = vdotq_s32(s0, va, vld1q_s8(b0 + k)); s1 = vdotq_s32(s1, va, vld1q_s8(b1 + k));
                s2 = vdotq_s32(s2, va, vld1q_s8(b2 + k)); s3 = vdotq_s32(s3, va, vld1q_s8(b3 + k));
            }
            c[n] = vaddvq_s32(s0); c[n + 1] = vaddvq_s32(s1); c[n + 2] = vaddvq_s32(s2); c[n + 3] = vaddvq_s32(s3);
        }
    }
#endif
    for (int r = 0; r < rows; ++r) {
        for (int j = n; j < N; ++j) {
            int32_t sum = 0;
            for (int k = 0; k < K; ++k) sum += (int32_t)a[(size_t)r * K + k] * (int32_t)b[(size_t)j * K + k];
            c[(size_t)r * c_stride + j] = sum;
        }
    }
}

// The W8A8 product of M rows x (row_stride floats apart, K each) with the weight's int8 rows b (N x K_op, rotated)
// into dst (M x N, zeroed), as the NPU path computes it: rotate, scale by the row's amax / 127, round to int8, sum
// in int32, de-quantize with the channel scales.
static void rknpu_cpu_w8a8(const float* x, size_t row_stride, int M, int K, int K_op, int N, const int8_t* b,
                           const float* signs, const float* chan, bool is_hadamard, float* dst, int n_omp) {
    const float hadamard_divisor = is_hadamard ? (float)rknpu2_calibration::hadamard_block_len(K) : 1.0f;
    const int pairs = (M + 1) / 2;
    #pragma omp parallel for if(n_omp > 1 && pairs >= 2 * n_omp) num_threads(n_omp) schedule(static)
    for (int pr = 0; pr < pairs; ++pr) {
        static thread_local std::vector<float> rotated;
        static thread_local std::vector<int8_t> a8;
        static thread_local std::vector<int32_t> acc;
        if (rotated.size() < (size_t)K_op) rotated.resize((size_t)K_op);
        if (a8.size() < (size_t)K_op * 2) a8.resize((size_t)K_op * 2);
        if (acc.size() < (size_t)N * 2) acc.resize((size_t)N * 2);
        const int m0 = pr * 2;
        const int rows = std::min(2, M - m0);
        float scale[2] = {0.0f, 0.0f};
        for (int r = 0; r < rows; ++r) {
            const float* src_row = x + (size_t)(m0 + r) * row_stride;
            const float* ready = src_row;
            if (is_hadamard) {
                rknpu2_calibration::hadamard_transform_signed(rotated.data(), src_row, signs, K, K_op);
                ready = rotated.data();
            }
            scale[r] = rknpu2_quantization::amax_fp32(ready, (size_t)K_op) / 127.0f;
            rknpu2_quantization::quantize_fp32_to_int8(ready, a8.data() + (size_t)r * K_op, (size_t)K_op, scale[r]);
        }
        rknpu_cpu_gemm_s8(a8.data(), rows, b, K_op, N, acc.data(), (size_t)N);
        for (int r = 0; r < rows; ++r) {
            rknpu2_quantization::dequant_acc_int32_to_fp32_perchan(dst + (size_t)(m0 + r) * N, acc.data() + (size_t)r * N, (size_t)N,
                                                                   scale[r] / hadamard_divisor, chan);
        }
    }
}''')

# the weight's int8 rows, kept at load
rep('''    // Per-tensor random sign vector for Hadamard Transform
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> hadamard_s_vectors;
''', '''    // Per-tensor random sign vector for Hadamard Transform
    std::unordered_map<const struct ggml_tensor *, std::vector<float>> hadamard_s_vectors;

    // RKNPU_CPU_NAMES: the rotated int8 rows (N x K_op, row-major) of the weights that compute on the CPU
    std::unordered_map<const struct ggml_tensor *, std::vector<int8_t>> cpu_b;
''')

rep('''        // Processing individual segments block-by-block
        size_t k_idx = 0;
        for (const auto& k_seg : k_segments) {''', '''        std::vector<int8_t> cpu_rows;
        const bool cpu_keep = b_int8 && per_channel && k_segments.size() == 1 && k_segments[0].size_k == K_op &&
                              !w4_codes_used && rknpu_cpu_name(tensor->name);
        if (cpu_keep) cpu_rows.assign((size_t)N * K_op, 0);

        // Processing individual segments block-by-block
        size_t k_idx = 0;
        for (const auto& k_seg : k_segments) {''')

rep('''                        const int global_n = n_seg.offset_n + i;
                        if (global_n < N) {
                            tensor_block_scales[k_idx * (size_t)N + global_n] = row_scale;
                        }
                    }
                } else {''', '''                        const int global_n = n_seg.offset_n + i;
                        if (global_n < N) {
                            tensor_block_scales[k_idx * (size_t)N + global_n] = row_scale;
                            if (cpu_keep) memcpy(cpu_rows.data() + (size_t)global_n * K_op, out_row, (size_t)K_op);
                        }
                    }
                } else {''')

rep('''                // Packing into chip native layout
                size_t bytes_written = pack_tensor_segment(seg_npu, current_write_ptr, k_seg, n_seg, pipeline);

                current_write_ptr += bytes_written;
            }
            ++k_idx;
        }
''', '''                // Packing into chip native layout
                size_t bytes_written = pack_tensor_segment(seg_npu, current_write_ptr, k_seg, n_seg, pipeline);

                current_write_ptr += bytes_written;
            }
            ++k_idx;
        }
        if (cpu_keep) {
            std::lock_guard<std::mutex> lock(ctx->mutex);
            ctx->cpu_b[tensor] = std::move(cpu_rows);
        }
''')

# the product
rep('''        // Cleaning the C-matrix buffer, every slice of it
        float* dst_data = (float*)get_tensor_real_ptr(dst);
''', '''        // Cleaning the C-matrix buffer, every slice of it
        float* dst_data = (float*)get_tensor_real_ptr(dst);

        // RKNPU_CPU_NAMES: this weight's product on the CPU, with the NPU path's arithmetic
        if (nbatch == 1 && pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT8 &&
            pipeline->npu_type_c == rknpu2_configuration::NPU_TYPE_INT32) {
            const int8_t* cpu_rows = nullptr;
            const float* cpu_signs = nullptr;
            const float* cpu_chan = nullptr;
            {
                std::lock_guard<std::mutex> lock(src0_buf_ctx->mutex);
                auto it = src0_buf_ctx->cpu_b.find(src0);
                if (it != src0_buf_ctx->cpu_b.end()) {
                    cpu_rows = it->second.data();   // map values are pointer-stable; entries are never erased
                    cpu_chan = src0_buf_ctx->quantized_tensor_scales.at(src0).data();
                    if (is_hadamard) cpu_signs = src0_buf_ctx->hadamard_s_vectors.at(src0).data();
                }
            }
            if (cpu_rows) {
                memset(dst_data, 0, (size_t)M * N * sizeof(float));
                rknpu_cpu_w8a8((const float*)src1_base, src1->nb[1] / sizeof(float), M, K, K_op, N, cpu_rows, cpu_signs, cpu_chan,
                               is_hadamard, dst_data, n_omp);
                if (g_rknpu_profile.on) {
                    const auto t_done = std::chrono::steady_clock::now();
                    g_rknpu_profile.node_ns += rknpu_profile::ns(t_node, t_done);
                    const std::string cpu_name = std::string(node->src[0]->name) + "@cpu";
                    g_rknpu_profile_names.end(cpu_name.c_str(), t_node, t_done);
                }
                continue;
            }
        }
''')

if "#include <regex>" not in s:
    s = s.replace("#include <vector>", "#include <regex>\n#include <vector>", 1)
open(p, "w").write(s)
print("patched")
