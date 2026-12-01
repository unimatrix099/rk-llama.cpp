// INT4 x INT4 -> INT16 accumulator behaviour on the RK3588 NPU: rows of A with L leading 7s (or -7s), B all 7s,
// so C = +-49 L exactly; prints what the NPU returns past the INT16 range (saturate, wrap or wider sums).
// Build on the board (from docs/backend):
//   gcc -O2 rknpu2-w4a4-sim/int16-overflow-probe.c rknpu2-native-layout.c -I. -I../../ggml/src/ggml-rknpu2 \
//       -I../../ggml/src/ggml-rknpu2/libs/include -L../../ggml/src/ggml-rknpu2/libs -lrknnrt -o /tmp/int16-probe
#include "rknpu2-native-layout.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <rknn_matmul_api.h>

static void pack_int4(uint8_t * dst, const int8_t * vals, int n) {
    for (int i = 0; i < n / 2; ++i)
        dst[i] = (uint8_t)(((uint8_t)vals[2*i] & 0x0F) | (((uint8_t)vals[2*i+1] & 0x0F) << 4));
}

static void swap_nibbles(uint8_t * buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        buf[i] = (uint8_t)((buf[i] >> 4) | (buf[i] << 4));
    }
}

// Run one INT4 matmul with the given AC layout. A_packed is row-major
// nibble-packed M x K. B_vals is UNPACKED K x N (one int4 value per byte) —
// the input convention of rknn_B_normal_layout_to_native_layout, determined
// empirically: feeding it nibble-packed data makes it read K*N/2 bytes past
// the buffer (heap garbage -> nondeterministic wrong results). C_out
// receives M*N int16, already row-major (gathered when ac_native).
// Returns 0 on success.
static int run_matmul(int M, int K, int N, int ac_native,
                      const uint8_t * A_packed, const int8_t * B_vals,
                      int16_t * C_out, int swap_a_nibbles) {
    rknn_matmul_info info;
    memset(&info, 0, sizeof(info));
    info.M = M; info.K = K; info.N = N;
    info.type = RKNN_INT4_MM_INT4_TO_INT16;
    info.B_layout  = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = ac_native ? RKNN_MM_LAYOUT_NATIVE : RKNN_MM_LAYOUT_NORM;

    rknn_matmul_io_attr io;
    rknn_matmul_ctx ctx = 0;
    if (rknn_matmul_create(&ctx, &info, &io) != 0) {
        fprintf(stderr, "create failed (M=%d K=%d N=%d ac_native=%d)\n",
                M, K, N, ac_native);
        return -1;
    }
    rknn_matmul_set_core_mask(ctx, RKNN_NPU_CORE_0);

    rknn_tensor_mem * A = rknn_create_mem(ctx, io.A.size);
    rknn_tensor_mem * B = rknn_create_mem(ctx, io.B.size);
    rknn_tensor_mem * C = rknn_create_mem(ctx, io.C.size);
    if (!A || !B || !C) { rknn_matmul_destroy(ctx); return -1; }

    const size_t row_bytes = (size_t)K / 2;

    if (!ac_native) {
        memcpy(A->virt_addr, A_packed, (size_t)M * row_bytes);
    } else {
        rknpu2_native_geom ga;
        if (rknpu2_native_geom_from_dims(io.A.dims, io.A.n_dims, &ga) != 0) {
            fprintf(stderr, "unexpected A dims (n_dims=%u)\n", io.A.n_dims);
            rknn_matmul_destroy(ctx);
            return -1;
        }
        // int4: sub elements per cell -> sub/2 bytes per cell
        const int cell_bytes = ga.sub / 2;
        const int row_cells  = ga.outer;
        uint8_t * scratch = malloc(row_bytes);
        for (int m = 0; m < M; ++m) {
            memcpy(scratch, A_packed + (size_t)m * row_bytes, row_bytes);
            if (swap_a_nibbles) swap_nibbles(scratch, row_bytes);
            rknpu2_native_scatter_row((uint8_t*)A->virt_addr, scratch,
                                      m, ga.m_stride, row_cells, cell_bytes);
        }
        free(scratch);
    }

    if (rknn_B_normal_layout_to_native_layout((void*)B_vals, B->virt_addr,
                                               K, N, &info) != 0) {
        fprintf(stderr, "B layout conversion failed\n");
        rknn_matmul_destroy(ctx);
        return -1;
    }

    if (rknn_matmul_set_io_mem(ctx, A, &io.A) != 0 ||
        rknn_matmul_set_io_mem(ctx, B, &io.B) != 0 ||
        rknn_matmul_set_io_mem(ctx, C, &io.C) != 0) {
        fprintf(stderr, "set_io_mem failed (ac_native=%d)\n", ac_native);
        rknn_matmul_destroy(ctx);
        return -1;
    }

    // CPU writes went through a cached mapping; flush them to the device
    // before the run (the backend does exactly this around every matmul).
    if (rknn_mem_sync(ctx, A, RKNN_MEMORY_SYNC_TO_DEVICE)   != 0 ||
        rknn_mem_sync(ctx, B, RKNN_MEMORY_SYNC_TO_DEVICE)   != 0) {
        fprintf(stderr, "mem_sync TO_DEVICE failed\n");
        rknn_matmul_destroy(ctx);
        return -1;
    }

    if (rknn_matmul_run(ctx) != 0) {
        fprintf(stderr, "run failed\n");
        rknn_matmul_destroy(ctx);
        return -1;
    }

    // ... and invalidate before the CPU reads the result back.
    if (rknn_mem_sync(ctx, C, RKNN_MEMORY_SYNC_FROM_DEVICE) != 0) {
        fprintf(stderr, "mem_sync FROM_DEVICE failed\n");
        rknn_matmul_destroy(ctx);
        return -1;
    }

    if (!ac_native) {
        memcpy(C_out, C->virt_addr, (size_t)M * N * sizeof(int16_t));
    } else {
        rknpu2_native_geom gc;
        if (rknpu2_native_geom_from_dims(io.C.dims, io.C.n_dims, &gc) != 0) {
            fprintf(stderr, "unexpected C dims (n_dims=%u)\n", io.C.n_dims);
            rknn_matmul_destroy(ctx);
            return -1;
        }
        const int cell_bytes = gc.sub * (int)sizeof(int16_t);
        for (int m = 0; m < M; ++m) {
            rknpu2_native_gather_row((uint8_t*)(C_out + (size_t)m * N),
                                     (const uint8_t*)C->virt_addr,
                                     m, gc.m_stride, gc.outer, cell_bytes);
        }
    }

    rknn_destroy_mem(ctx, A);
    rknn_destroy_mem(ctx, B);
    rknn_destroy_mem(ctx, C);
    rknn_matmul_destroy(ctx);
    return 0;
}

int main(void) {
    const int M = 32, K = 8192, N = 64;
    int8_t * a = calloc((size_t)M * K, 1), * b = malloc((size_t)K * N);
    uint8_t * ap = malloc((size_t)M * K / 2);
    int16_t * c = malloc((size_t)M * N * 2);
    int L[32];
    for (int m = 0; m < M; ++m) {
        L[m] = (m % 16) * 512 + (m % 16 ? 0 : 16);   // 16 .. 7680 leading values
        for (int k = 0; k < L[m]; ++k) a[(size_t)m * K + k] = m < 16 ? 7 : -7;
        pack_int4(ap + (size_t)m * K / 2, a + (size_t)m * K, K);
    }
    memset(b, 7, (size_t)K * N);
    if (run_matmul(M, K, N, 0, ap, b, c, 0) != 0) return 1;
    printf("     L      exact      npu   (int16 wrap would give)\n");
    for (int m = 0; m < M; ++m) {
        const long ex = (m < 16 ? 49L : -49L) * L[m];
        printf("%6d %10ld %8d   %8d%s\n", L[m], ex, c[(size_t)m * N], (int16_t)ex, c[(size_t)m * N + N - 1] == c[(size_t)m * N] ? "" : "  (columns differ)");
    }
    return 0;
}
