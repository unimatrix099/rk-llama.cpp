/* Times one decode-shaped matrix product (M x K times K x N, M = 1 unless given) on the RK3588 NPU for each
 * rknn_matmul type, as the rknpu2 backend runs it: N split over the three NPU cores, one context and thread each.
 * Prints whether the type is supported, the bytes of B (the weights) and the time and read rate of a product.
 *
 * build: gcc -O2 -o mmbench mmbench.c -I<ggml-rknpu2>/libs/include -L<ggml-rknpu2>/libs -lrknnrt -lpthread
 * usage: [CORES=n] [SAME_DOMAIN=1] mmbench [K] [N] [M] [runs] [B_layout] [AC_layout]
 * (CORES=1 runs one core's third of N alone, to see how the cores scale) */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rknn_api.h"
#include "rknn_matmul_api.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

typedef struct { rknn_matmul_ctx ctx; rknn_tensor_mem *A, *B, *C; int runs; int ok; } part_t;

static void * run_part(void * p) {
    part_t * part = (part_t *) p;
    for (int i = 0; i < part->runs; i++) {
        if (rknn_matmul_run(part->ctx) != 0) { part->ok = 0; break; }
    }
    return NULL;
}

int main(int argc, char ** argv) {
    const int K = argc > 1 ? atoi(argv[1]) : 2560, N = argc > 2 ? atoi(argv[2]) : 9216, M = argc > 3 ? atoi(argv[3]) : 1;
    const int runs = argc > 4 ? atoi(argv[4]) : 30, b_layout = argc > 5 ? atoi(argv[5]) : 1, ac_layout = argc > 6 ? atoi(argv[6]) : 0;
    const int types[] = {1, 2, 10};
    const int bfill = getenv("BFILL") ? atoi(getenv("BFILL")) : 1, afill = getenv("AFILL") ? atoi(getenv("AFILL")) : 1;
    const int ncores = getenv("CORES") ? atoi(getenv("CORES")) : 3, same_domain = getenv("SAME_DOMAIN") != NULL;
    const rknn_core_mask masks[3] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
    printf("M=%d K=%d N=%d (3 cores, N/3 each) B_layout=%d AC_layout=%d runs=%d\n", M, K, N, b_layout, ac_layout, runs);
    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) {
        part_t parts[3];
        memset(parts, 0, sizeof parts);
        size_t b_bytes = 0, a_bytes = 0, c_bytes = 0;
        int created = 0, ok = 1;
        for (int c = 0; c < ncores && ok; c++) {
            rknn_matmul_info info;
            memset(&info, 0, sizeof info);
            info.M = M; info.K = K; info.N = N / 3;
            info.type = (rknn_matmul_type) types[t];
            info.B_layout = (int16_t) b_layout; info.AC_layout = (int16_t) ac_layout;
            info.iommu_domain_id = same_domain ? 0 : c;
            rknn_matmul_io_attr io;
            memset(&io, 0, sizeof io);
            if (rknn_matmul_create(&parts[c].ctx, &info, &io) != 0) { ok = 0; break; }
            created++;
            rknn_matmul_set_core_mask(parts[c].ctx, masks[c]);
            parts[c].A = rknn_create_mem(parts[c].ctx, io.A.size);
            parts[c].B = rknn_create_mem(parts[c].ctx, io.B.size);
            parts[c].C = rknn_create_mem(parts[c].ctx, io.C.size);
            if (!parts[c].A || !parts[c].B || !parts[c].C) { ok = 0; break; }
            for (uint32_t i = 0; i < io.B.size; i++) ((unsigned char *) parts[c].B->virt_addr)[i] = (unsigned char) (bfill == 0 ? 0 : bfill == 1 ? (rand() & 0x33) : bfill == 2 ? rand() : (rand() % 8 == 0 ? rand() : 0));
            memset(parts[c].A->virt_addr, afill, io.A.size);
            if (rknn_matmul_set_io_mem(parts[c].ctx, parts[c].A, &io.A) != 0 || rknn_matmul_set_io_mem(parts[c].ctx, parts[c].B, &io.B) != 0 ||
                rknn_matmul_set_io_mem(parts[c].ctx, parts[c].C, &io.C) != 0) { ok = 0; break; }
            a_bytes += io.A.size; b_bytes += io.B.size; c_bytes += io.C.size;
            parts[c].ok = 1;
        }
        if (ok) {
            double best = 1e30, total = 0;
            for (int rep = 0; rep < 4; rep++) {
                pthread_t th[3];
                for (int c = 0; c < ncores; c++) parts[c].runs = rep == 0 ? 3 : runs;
                const double t0 = now();
                for (int c = 0; c < ncores; c++) pthread_create(&th[c], NULL, run_part, &parts[c]);
                for (int c = 0; c < ncores; c++) pthread_join(th[c], NULL);
                const double ms = (now() - t0) / parts[0].runs;
                if (rep > 0) { total += ms; if (ms < best) best = ms; }
            }
            for (int c = 0; c < ncores; c++) ok = ok && parts[c].ok;
            printf("%-36s %s  A %7zu B %9zu C %8zu bytes  %7.3f ms/product (best %7.3f)  %5.1f GB/s of B\n", get_matmul_type_string((rknn_matmul_type) types[t]),
                   ok ? "ok    " : "RUNERR", a_bytes, b_bytes, c_bytes, total / 3, best, b_bytes / 1e9 / (total / 3 / 1e3));
        } else {
            printf("%-36s unsupported (create or memory failed)\n", get_matmul_type_string((rknn_matmul_type) types[t]));
        }
        for (int c = 0; c < created; c++) {
            if (parts[c].A) rknn_destroy_mem(parts[c].ctx, parts[c].A);
            if (parts[c].B) rknn_destroy_mem(parts[c].ctx, parts[c].B);
            if (parts[c].C) rknn_destroy_mem(parts[c].ctx, parts[c].C);
            rknn_matmul_destroy(parts[c].ctx);
        }
    }
    return 0;
}
