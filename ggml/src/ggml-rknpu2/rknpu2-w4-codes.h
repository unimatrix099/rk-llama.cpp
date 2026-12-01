#pragma once
// Precomputed W4A4 weight codes (RKNPU_W4_CODES=<dir>): int4 codes and per-row scales for a weight, in the
// rotated basis the backend's W4A4_HADAMARD pipeline uses, made offline (e.g. by GPTQ:
// docs/backend/rknpu2-w4a4-sim/gptq-w4.cpp). The backend packs them instead of rounding the weight itself.
//
// File <dir>/<tensor name>.w4, little endian:
//   uint32 magic 'RKW4', uint32 version 1
//   int32  K, K_op, N, hb          hb = rknpu2_calibration::hadamard_block_len(K), K_op = hadamard_k_op(K)
//   int32  kseg                    scale granularity along K: 0 = one scale per row; else one per row per
//                                  chunk [c*kseg, (c+1)*kseg) of K_op (the backend's K segments are 8192 long)
//   uint64 seed                    sign seed of the tensor (rknpu_w4_sign_seed)
//   uint64 data_hash               rknpu_w4_data_hash of the tensor's bytes in the GGUF the codes are for (the
//                                  model that runs with them, e.g. the Q4_0 file even when the codes come from Q8_0)
//   float  scales[n_chunks][N]     per K chunk and output row, the dequant scale (value = code * scale);
//                                  n_chunks = kseg ? ceil(K_op / kseg) : 1
//   uint8  codes[N][K_op / 2]      int4 in [-7, 7], low nibble = even k (quantize_fp32_to_int4_packed)

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const uint32_t RKNPU_W4_MAGIC = 0x34574B52u;   // "RKW4"
static const uint32_t RKNPU_W4_VERSION = 1;

struct rknpu_w4_header {
    uint32_t magic = RKNPU_W4_MAGIC, version = RKNPU_W4_VERSION;
    int32_t K = 0, K_op = 0, N = 0, hb = 0, kseg = 0;
    uint64_t seed = 0, data_hash = 0;
    int n_chunks() const { return kseg > 0 ? (K_op + kseg - 1) / kseg : 1; }
};

// The Hadamard sign seed of a weight: FNV-1a of its name, or of K_op with RKNPU_SHARED_SIGNS=1 (all weights
// with the same K_op share one sign vector); the signs are mt19937(seed) draws of uniform_int(0, 1), 0 -> -1
static inline uint64_t rknpu_w4_sign_seed(const char* name, int K_op, bool shared_signs) {
    uint64_t seed = 1469598103934665603ull;
    if (shared_signs) return (seed ^ (uint64_t)K_op) * 1099511628211ull;
    for (const char* c = name; *c; ++c) seed = (seed ^ (uint8_t)*c) * 1099511628211ull;
    return seed;
}

// FNV-1a over the tensor's bytes, 8 at a time (tail bytewise): identifies the exact weights the codes are for
static inline uint64_t rknpu_w4_data_hash(const void* data, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* p = (const uint8_t*)data;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, p + i, 8); h = (h ^ w) * 1099511628211ull; }
    for (; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

static inline bool rknpu_w4_write(const std::string& path, const rknpu_w4_header& h,
                                  const std::vector<float>& scales, const std::vector<uint8_t>& codes) {
    if (scales.size() != (size_t)h.N * h.n_chunks() || codes.size() != (size_t)h.N * (h.K_op / 2)) return false;
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(&h.magic, 4, 1, f) == 1 && fwrite(&h.version, 4, 1, f) == 1 &&
              fwrite(&h.K, 4, 1, f) == 1 && fwrite(&h.K_op, 4, 1, f) == 1 && fwrite(&h.N, 4, 1, f) == 1 &&
              fwrite(&h.hb, 4, 1, f) == 1 && fwrite(&h.kseg, 4, 1, f) == 1 && fwrite(&h.seed, 8, 1, f) == 1 && fwrite(&h.data_hash, 8, 1, f) == 1 &&
              fwrite(scales.data(), 4, scales.size(), f) == scales.size() &&
              fwrite(codes.data(), 1, codes.size(), f) == codes.size();
    return fclose(f) == 0 && ok;
}

// false if the file is missing, not version 1, or its size differs from what the header claims (checked
// before allocating); the caller checks K/K_op/N/hb/seed against its own
static inline bool rknpu_w4_read(const std::string& path, rknpu_w4_header& h,
                                 std::vector<float>& scales, std::vector<uint8_t>& codes) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = fread(&h.magic, 4, 1, f) == 1 && fread(&h.version, 4, 1, f) == 1 &&
              fread(&h.K, 4, 1, f) == 1 && fread(&h.K_op, 4, 1, f) == 1 && fread(&h.N, 4, 1, f) == 1 &&
              fread(&h.hb, 4, 1, f) == 1 && fread(&h.kseg, 4, 1, f) == 1 && fread(&h.seed, 8, 1, f) == 1 && fread(&h.data_hash, 8, 1, f) == 1 &&
              h.magic == RKNPU_W4_MAGIC && h.version == RKNPU_W4_VERSION &&
              h.N > 0 && h.K_op > 0 && h.K_op % 2 == 0 && h.N < (1 << 24) && h.K_op < (1 << 20) && h.kseg >= 0;
    if (ok) {   // the sizes the header claims must be exactly the file's, before anything is allocated
        const long pos = ftell(f);
        ok = pos > 0 && fseek(f, 0, SEEK_END) == 0;
        const long end = ok ? ftell(f) : -1;
        const size_t want = (size_t)h.N * h.n_chunks() * 4 + (size_t)h.N * (h.K_op / 2);
        ok = ok && end >= pos && (size_t)(end - pos) == want && fseek(f, pos, SEEK_SET) == 0;
    }
    if (ok) {
        scales.resize((size_t)h.N * h.n_chunks());
        codes.resize((size_t)h.N * (h.K_op / 2));
        ok = fread(scales.data(), 4, scales.size(), f) == scales.size() &&
             fread(codes.data(), 1, codes.size(), f) == codes.size();
    }
    fclose(f);
    return ok;
}
