"""The digit pipelines' activation preparation at decode (one row) on ggml's OpenMP team, as the W4A4 path does it:
Hadamard blocks per thread, the row's amax from per-thread parts, then quantization and digit splitting in
64-element chunks per thread. Element-exact against the per-row loop (blocks are independent, max is order-free).

usage: patch_digits_team.py <ggml-rknpu2>/ggml-rknpu2.cpp     (after patch_digits.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "digit_prep_on_team" in s:
    print("already patched")
    sys.exit(0)

a = '''                    // if(M > 1): at decode a single row costs a few us of NEON;
                    // forming a team per node is what libgomp punishes (#3)
                    #pragma omp parallel for if(M > 1) num_threads(n_omp)
                    for (int m = 0; m < (prep_on_team ? 0 : M); ++m) {'''
assert s.count(a) == 1, s.count(a)
s = s.replace(a, '''                    // The same for the digit pipelines (W4A8 / W4A12): after the rotation and the amax, each
                    // thread quantizes its chunks and splits them into the digit rows
                    const bool digit_prep_on_team = M == 1 && n_omp > 1 && n_omp <= 64 && !prep_serial && a_digits > 1 &&
                                                    pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4 && a_native;
                    if (digit_prep_on_team) {
                        const float* src_row = x;
                        static thread_local std::vector<float> signed_row, full_row;
                        static thread_local std::vector<uint8_t> digit_rows;
                        if (is_hadamard) {
                            if (signed_row.size() < (size_t)K) signed_row.resize((size_t)K);
                            if (full_row.size() < (size_t)K_op) full_row.resize((size_t)K_op);
                        }
                        const size_t row_bytes = (size_t)K_seg_op / 2;
                        if (digit_rows.size() < row_bytes * a_digits) digit_rows.resize(row_bytes * a_digits);
                        float* const signed_p = signed_row.data();
                        float* const full_p = full_row.data();
                        uint8_t* const digits_p = digit_rows.data();
                        float amax_part[64];
                        float iscale = 0.0f;
                        const int a_max = a_digits == 2 ? 119 : 1911;
                        const int block = is_hadamard ? rknpu2_calibration::hadamard_block_len(K) : 1;
                        const int n_blocks = is_hadamard ? K_op / block : 0;
                        const int CH = 64;
                        const int n_chunks = (K_seg_op + CH - 1) / CH;
                        #pragma omp parallel num_threads(n_omp)
                        {
                            const int t = omp_get_thread_num();
                            const int T = omp_get_num_threads();
                            if (is_hadamard) {
                                for (int b = t; b < n_blocks; b += T) {
                                    const int off = b * block;
                                    const int lim = std::min(off + block, K);
                                    if (lim > off) {
                                        rknpu2_quantization::mul_fp32(signed_p + off, src_row + off, s_vec.data() + off, lim - off);
                                    }
                                    rknpu2_calibration::hadamard_transform_block(full_p, signed_p, K, K_op, b);
                                }
                                #pragma omp barrier
                            }
                            const float* ready = (is_hadamard ? full_p : src_row) + k_seg.offset_k;
                            const int e0 = (n_chunks * t / T) * CH;
                            const int e1 = std::min((n_chunks * (t + 1) / T) * CH, K_seg_op);
                            amax_part[t] = e1 > e0 ? rknpu2_quantization::amax_fp32(ready + e0, e1 - e0) : 0.0f;
                            #pragma omp barrier
                            #pragma omp single
                            {
                                float mx = 0.0f;
                                for (int i = 0; i < T; ++i) mx = std::max(mx, amax_part[i]);
                                scales_A[0] = mx / (float)a_max;
                                iscale = mx > 0.0f ? (float)a_max / mx : 0.0f;
                            }
                            for (int k = e0; k < e1; k += 2) {
                                int32_t v0 = std::max(-a_max, std::min(a_max, (int32_t)lrintf(ready[k] * iscale)));
                                int32_t v1 = std::max(-a_max, std::min(a_max, (int32_t)lrintf(ready[k + 1] * iscale)));
                                for (int dg = 0; dg < a_digits; ++dg) {
                                    const int32_t lo0 = ((v0 + 8) & 15) - 8, lo1 = ((v1 + 8) & 15) - 8;
                                    v0 = (v0 - lo0) >> 4;
                                    v1 = (v1 - lo1) >> 4;
                                    digits_p[(size_t)dg * row_bytes + k / 2] = (uint8_t)((lo0 & 0x0F) | ((lo1 & 0x0F) << 4));
                                }
                            }
                        }
                        for (int dg = 0; dg < a_digits; ++dg) {
                            rknpu2_native_scatter_row((uint8_t*)dst_base, digits_p + (size_t)dg * row_bytes, dg,
                                                      a_geom.m_stride, a_geom.outer, a_geom.sub / 2);
                        }
                    }

                    // if(M > 1): at decode a single row costs a few us of NEON;
                    // forming a team per node is what libgomp punishes (#3)
                    #pragma omp parallel for if(M > 1) num_threads(n_omp)
                    for (int m = 0; m < ((prep_on_team || digit_prep_on_team) ? 0 : M); ++m) {''', 1)
open(p, "w").write(s)
print("patched")
