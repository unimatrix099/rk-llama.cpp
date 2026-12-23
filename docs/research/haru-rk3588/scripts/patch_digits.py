"""Adds the digit-split pipelines W4A8_HADAMARD and W4A12_HADAMARD to the rknpu2 backend: int4 weights with
activations of 8 or 12 bits, each activation row sent as 2 or 3 rows of base-16 digits in [-8, 7] to one
INT4 x INT4 product (which costs the same for 1 to 8 rows) and recombined from the int16 results.

usage: patch_digits.py <ggml-rknpu2 directory>
"""
import sys

d = sys.argv[1]


def edit(name, pairs):
    p = d + "/" + name
    s = open(p).read()
    if "a_digits" in s:
        print(name, "already patched")
        return
    for old, new in pairs:
        assert s.count(old) == 1, (name, old[:70], s.count(old))
        s = s.replace(old, new, 1)
    open(p, "w").write(s)
    print(name, "patched")


edit("rknpu2-configuration.h", [(
    '''    rknn_matmul_layout ac_layout;
};''',
    '''    rknn_matmul_layout ac_layout;

    // Rows of base-16 digits an activation row is sent as (INT4 activations only): 1 is plain 4-bit
    // activations; 2 and 3 give 8- and 12-bit activations from the same INT4 x INT4 product, whose time does
    // not depend on the row count at decode (measured: 0.42 ms for 1 to 8 rows of a 2560 x 9216 weight).
    int a_digits = 1;
};''')])

edit("rknpu2-configuration.cpp", [(
    '''            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ w4a4_ac_layout
        }
    };''',
    '''            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ w4a4_ac_layout
        },
        {
            /* .pipeline_name = */ "W4A8_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NATIVE,
            /* .a_digits      = */ 2
        },
        {
            /* .pipeline_name = */ "W4A12_HADAMARD",
            /* .npu_type_a    = */ NPU_TYPE_INT4,
            /* .npu_type_b    = */ NPU_TYPE_INT4,
            /* .npu_type_c    = */ NPU_TYPE_INT16,
            /* .mm_type       = */ RKNN_INT4_MM_INT4_TO_INT16,
            /* .k_align       = */ 32,
            /* .n_align       = */ 64,
            /* .effective_k   = */ w4a4_kseg,
            /* .use_hadamard  = */ true,
            /* .ac_layout     = */ RKNN_MM_LAYOUT_NATIVE,
            /* .a_digits      = */ 3
        }
    };''')])

edit("ggml-rknpu2.cpp", [
    # the fused W4A4 jobs know one row per activation row
    ('''    if (p->npu_type_a != rknpu2_configuration::NPU_TYPE_INT4 || p->npu_type_c != rknpu2_configuration::NPU_TYPE_INT16 ||''',
     '''    if (p->a_digits > 1) return false;   // digit rows are handled by the generic path only
    if (p->npu_type_a != rknpu2_configuration::NPU_TYPE_INT4 || p->npu_type_c != rknpu2_configuration::NPU_TYPE_INT16 ||'''),
    # the context holds a_digits rows per activation row
    ('''        const auto* pipeline = config.resolve_op_support(src0);
        if (!pipeline) continue;

        // Initializing Hadamard Transform Logic. Block-diagonal FWHT keeps''',
     '''        const auto* pipeline = config.resolve_op_support(src0);
        if (!pipeline) continue;

        // Digit rows (W4A8 / W4A12): activation row m is rows m * a_digits + d of the product, d the power of 16
        const int a_digits = std::max(1, pipeline->a_digits);
        M_op *= a_digits;

        // Initializing Hadamard Transform Logic. Block-diagonal FWHT keeps'''),
    ('''        const bool pipelined_node = rknpu_pipeline_enabled() && nbatch == 1 && M > 256 &&''',
     '''        const bool pipelined_node = rknpu_pipeline_enabled() && nbatch == 1 && M > 256 && a_digits == 1 &&'''),
    ('''                    const bool prep_on_team = M == 1 && n_omp > 1 && n_omp <= 64 && !prep_serial &&''',
     '''                    const bool prep_on_team = M == 1 && n_omp > 1 && n_omp <= 64 && !prep_serial && a_digits == 1 &&'''),
    ('''                        else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4) {
                            // clip < 1 saturates the far tail for finer steps
                            // on the mass (RKNPU_A_CLIP, decode research #3d)
                            scales_A[m] = a_clip *''',
     '''                        else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4 && a_digits > 1) {
                            // The row as integers of a_digits base-16 digits in [-8, 7]: 16 hi + lo spans
                            // [-136, 119], and three digits [-2184, 1911]; the symmetric part is used.
                            GGML_ASSERT(a_native && "RKNPU2: digit rows need the native A layout");
                            const int a_max = a_digits == 2 ? 119 : 1911;
                            const float amax = rknpu2_quantization::amax_fp32(ready_row, K_seg_op);
                            scales_A[m] = amax / (float)a_max;
                            const float iscale = amax > 0.0f ? (float)a_max / amax : 0.0f;
                            static thread_local std::vector<int32_t> digit_vals;
                            grow(digit_vals, (size_t)K_seg_op);
                            grow(packed_row, (size_t)K_seg_op / 2);
                            int32_t* v = digit_vals.data();
                            for (int k = 0; k < K_seg_op; ++k) {
                                v[k] = std::max(-a_max, std::min(a_max, (int32_t)lrintf(ready_row[k] * iscale)));
                            }
                            for (int dg = 0; dg < a_digits; ++dg) {
                                uint8_t* pr = packed_row.data();
                                for (int k = 0; k < K_seg_op; k += 2) {
                                    const int32_t lo0 = ((v[k] + 8) & 15) - 8, lo1 = ((v[k + 1] + 8) & 15) - 8;
                                    v[k] = (v[k] - lo0) >> 4;
                                    v[k + 1] = (v[k + 1] - lo1) >> 4;
                                    pr[k / 2] = (uint8_t)((lo0 & 0x0F) | ((lo1 & 0x0F) << 4));
                                }
                                rknpu2_native_scatter_row((uint8_t*)dst_base, pr, m * a_digits + dg,
                                                          a_geom.m_stride, a_geom.outer, a_geom.sub / 2);
                            }
                        }
                        else if (pipeline->npu_type_a == rknpu2_configuration::NPU_TYPE_INT4) {
                            // clip < 1 saturates the far tail for finer steps
                            // on the mass (RKNPU_A_CLIP, decode research #3d)
                            scales_A[m] = a_clip *'''),
    ('''                                if (c_native[idx]) {
                                    rknpu2_quantization::dequant_acc_int16_tiled_perchan(
                                        dst_ptr, (const int16_t*)mem_C_segments[idx]->virt_addr,
                                        m, c_geoms[idx].m_stride, c_geoms[idx].outer, c_geoms[idx].sub,
                                        N_segment, common, chan);
                                } else {''',
     '''                                if (c_native[idx]) {
                                    // digit row d of row m weighs 16^d
                                    float digit_common = common;
                                    for (int dg = 0; dg < a_digits; ++dg, digit_common *= 16.0f) {
                                        rknpu2_quantization::dequant_acc_int16_tiled_perchan(
                                            dst_ptr, (const int16_t*)mem_C_segments[idx]->virt_addr,
                                            m * a_digits + dg, c_geoms[idx].m_stride, c_geoms[idx].outer, c_geoms[idx].sub,
                                            N_segment, digit_common, chan);
                                    }
                                } else {
                                    GGML_ASSERT(a_digits == 1 && "RKNPU2: digit rows need the native C layout");'''),
    ('''                    bool rows_path = M > 1 && pipeline->npu_type_c == rknpu2_configuration::NPU_TYPE_INT16 && b_per_channel;''',
     '''                    bool rows_path = M > 1 && a_digits == 1 && pipeline->npu_type_c == rknpu2_configuration::NPU_TYPE_INT16 && b_per_channel;'''),
])
