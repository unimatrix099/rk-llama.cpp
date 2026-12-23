"""The digit pipelines' activation preparation at decode (one row) on the calling thread with NEON, instead of
on the OpenMP team (patch_digits_team.py): a row of 2,560 to 9,216 values costs less than forming the team and its
three barriers. The rotation is computed once for a matrix whose K is split into segments (ffn_down), not once a
segment. Element-exact against the team's path (vcvtnq_s32_f32 rounds as lrintf does).

RKNPU_DIGIT_SERIAL=0 returns to the team.

usage: patch_digits_serial.py <ggml-rknpu2>/ggml-rknpu2.cpp     (after patch_digits_team.py)
"""
import sys

p = sys.argv[1]
s = open(p).read()
if "digit_prep_serial" in s:
    print("already patched")
    sys.exit(0)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


# the row's digits, NEON
rep("static rknpu_profile g_rknpu_profile;", '''static rknpu_profile g_rknpu_profile;

// One activation row of a digit pipeline: round(ready[k] * iscale) clamped to +-a_max, split into a_digits base-16
// digits in [-8, 7] (value = sum of 16^d * digit d), digit d of elements 2j and 2j+1 packed into byte j (low nibble
// first) of row d of `digits` (rows row_bytes apart). n is even.
static void rknpu_digit_rows(const float* ready, int n, float iscale, int a_max, int a_digits, uint8_t* digits, size_t row_bytes) {
    int k = 0;
#ifdef __ARM_NEON
    const float32x4_t vs = vdupq_n_f32(iscale);
    const int32x4_t hi = vdupq_n_s32(a_max), lo = vdupq_n_s32(-a_max);
    const int16x8_t eight = vdupq_n_s16(8), fifteen = vdupq_n_s16(15);
    for (; k + 16 <= n; k += 16) {
        int32x4_t q[4];
        for (int i = 0; i < 4; ++i) {
            q[i] = vmaxq_s32(lo, vminq_s32(hi, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ready + k + 4 * i), vs))));
        }
        const int16x8_t w0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
        const int16x8_t w1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
        int16x8_t ev = vuzp1q_s16(w0, w1), od = vuzp2q_s16(w0, w1);   // elements 2j, and 2j+1
        for (int dg = 0; dg < a_digits; ++dg) {
            const int16x8_t le = vsubq_s16(vandq_s16(vaddq_s16(ev, eight), fifteen), eight);
            const int16x8_t lod = vsubq_s16(vandq_s16(vaddq_s16(od, eight), fifteen), eight);
            ev = vshrq_n_s16(vsubq_s16(ev, le), 4);
            od = vshrq_n_s16(vsubq_s16(od, lod), 4);
            const uint16x8_t b = vorrq_u16(vreinterpretq_u16_s16(vandq_s16(le, fifteen)),
                                           vshlq_n_u16(vreinterpretq_u16_s16(vandq_s16(lod, fifteen)), 4));
            vst1_u8(digits + (size_t)dg * row_bytes + k / 2, vmovn_u16(b));
        }
    }
#endif
    for (; k < n; k += 2) {
        int32_t v0 = std::max(-a_max, std::min(a_max, (int32_t)lrintf(ready[k] * iscale)));
        int32_t v1 = std::max(-a_max, std::min(a_max, (int32_t)lrintf(ready[k + 1] * iscale)));
        for (int dg = 0; dg < a_digits; ++dg) {
            const int32_t lo0 = ((v0 + 8) & 15) - 8, lo1 = ((v1 + 8) & 15) - 8;
            v0 = (v0 - lo0) >> 4;
            v1 = (v1 - lo1) >> 4;
            digits[(size_t)dg * row_bytes + k / 2] = (uint8_t)((lo0 & 0x0F) | ((lo1 & 0x0F) << 4));
        }
    }
}''')

rep('''                    const bool digit_prep_on_team = M == 1 && n_omp > 1 && n_omp <= 64 && !prep_serial && a_digits > 1 &&
                                                    pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4 && a_native;''',
    '''                    // On the calling thread (RKNPU_DIGIT_SERIAL, default on): a row costs less than forming the team
                    static const bool digit_serial_enabled = []() {
                        const char* e = std::getenv("RKNPU_DIGIT_SERIAL");
                        return e == nullptr || std::atoi(e) != 0;
                    }();
                    const bool digit_prep_serial = digit_serial_enabled && M == 1 && nbatch == 1 && a_digits > 1 && (K_seg_op % 2) == 0 &&
                                                   pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4 && a_native;
                    if (digit_prep_serial) {
                        static thread_local std::vector<float> signed_row, full_row;
                        static thread_local std::vector<uint8_t> digit_rows;
                        const float* ready = x + k_seg.offset_k;
                        if (is_hadamard) {
                            if (k_idx == 0) {   // the rotation of the whole row, kept for the K segments after the first
                                if (signed_row.size() < (size_t)K) signed_row.resize((size_t)K);
                                if (full_row.size() < (size_t)K_op) full_row.resize((size_t)K_op);
                                const int block = rknpu2_calibration::hadamard_block_len(K);
                                rknpu2_quantization::mul_fp32(signed_row.data(), x, s_vec.data(), (size_t)K);
                                for (int b = 0; b < K_op / block; ++b) {
                                    rknpu2_calibration::hadamard_transform_block(full_row.data(), signed_row.data(), K, K_op, b);
                                }
                            }
                            ready = full_row.data() + k_seg.offset_k;
                        }
                        const size_t row_bytes = (size_t)K_seg_op / 2;
                        if (digit_rows.size() < row_bytes * a_digits) digit_rows.resize(row_bytes * a_digits);
                        const int a_max = a_digits == 2 ? 119 : 1911;
                        const float mx = rknpu2_quantization::amax_fp32(ready, (size_t)K_seg_op);
                        scales_A[0] = mx / (float)a_max;
                        rknpu_digit_rows(ready, K_seg_op, mx > 0.0f ? (float)a_max / mx : 0.0f, a_max, a_digits, digit_rows.data(), row_bytes);
                        for (int dg = 0; dg < a_digits; ++dg) {
                            rknpu2_native_scatter_row((uint8_t*)dst_base, digit_rows.data() + (size_t)dg * row_bytes, dg,
                                                      a_geom.m_stride, a_geom.outer, a_geom.sub / 2);
                        }
                    }
                    const bool digit_prep_on_team = !digit_prep_serial && M == 1 && n_omp > 1 && n_omp <= 64 && !prep_serial && a_digits > 1 &&
                                                    pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4 && a_native;''')

rep("for (int m = 0; m < ((prep_on_team || digit_prep_on_team) ? 0 : M); ++m) {",
    "for (int m = 0; m < ((prep_on_team || digit_prep_on_team || digit_prep_serial) ? 0 : M); ++m) {")
open(p, "w").write(s)
print("patched")
