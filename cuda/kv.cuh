#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

// NVFP4 block layout and scalar-exact helpers for the KV and DSA caches.
// Reference: ggml/src/ggml-common.h:238-244 (QK_NVFP4=64, QK_NVFP4_SUB=16,
// block_nvfp4 {d[4], qs[32]} = 36 bytes), ggml-common.h:1156-1159
// (kvalues_mxfp4 doubled E2M1 table), ggml-quants.c:381-414
// (quantize_row_nvfp4_ref, low nibble x[j], high nibble x[j+8]),
// ggml-impl.h:555-610 (UE4M3 decode/encode), and
// ggml-cuda/dequantize.cuh:462-472 (dequantize_nvfp4).
namespace nvfp4 {

constexpr int QK = 64;
constexpr int SUB = 16;
constexpr int SUB_BLOCKS = QK / SUB;
constexpr int BLOCK_BYTES = 36;

struct Block {
    uint8_t d[SUB_BLOCKS];
    uint8_t qs[QK / 2];
};
static_assert(sizeof(Block) == BLOCK_BYTES,
              "block_nvfp4 must be 36 bytes: 4 UE4M3 scales plus 32 packed E2M1 bytes");

// Per layer and position: K is 256 elements (4 blocks), then V is 256
// elements (4 blocks). DSA keys are 128 elements (2 blocks) padded to 80
// bytes so every row keeps 16-byte alignment.
constexpr int KV_BLOCKS = 4;
constexpr int KV_ROW_BLOCKS = 2 * KV_BLOCKS;
constexpr int KEY_BLOCKS = 2;
constexpr size_t KV_ROW_BYTES = KV_ROW_BLOCKS * BLOCK_BYTES;
constexpr size_t KEY_ROW_BYTES = KEY_BLOCKS * BLOCK_BYTES;
constexpr size_t KEY_STRIDE = 80;
static_assert(KV_ROW_BYTES == 288, "K/V row must be 288 bytes");
static_assert(KEY_ROW_BYTES == 72, "DSA key row must use 72 bytes");
static_assert(KEY_STRIDE >= KEY_ROW_BYTES && KEY_STRIDE % 16 == 0,
              "DSA key stride must pad 72 bytes to a 16-byte multiple");

// kvalues_mxfp4: E2M1 values doubled so UE4M3 decode can return scale * 0.5.
// Index order matches the reference table, including the duplicate zero at
// indices 0 and 8; the reference quantizer keeps the earlier index on ties.
__host__ __device__ inline int8_t e2m1_value(int code) {
#ifdef __CUDA_ARCH__
    int mag = __byte_perm(0x03020100u, 0x0c080604u, code & 7);
    return (code & 8) ? -mag : mag;
#else
    switch (code & 15) {
    case 0:
    case 8:
        return 0;
    case 1:
        return 1;
    case 2:
        return 2;
    case 3:
        return 3;
    case 4:
        return 4;
    case 5:
        return 6;
    case 6:
        return 8;
    case 7:
        return 12;
    case 9:
        return -1;
    case 10:
        return -2;
    case 11:
        return -3;
    case 12:
        return -4;
    case 13:
        return -6;
    case 14:
        return -8;
    case 15:
        return -12;
    default:
        return 0;
    }
#endif
}

// ggml-impl.h:557-571: UE4M3 is unsigned E4M3 with bias 7; the result is
// scale * 0.5 to match kvalues_mxfp4. Codes 0x00 and 0x7F decode to zero.
__host__ __device__ inline float ue4m3_to_fp32(uint8_t x) {
#ifdef __CUDA_ARCH__
    // Rebias the four exponent bits for FP32 and fold the half-scale into the bias.
    unsigned bits = x & 127;
    float normal = __uint_as_float((119u << 23) + (bits << 20));
    return x == 0x7f ? 0.f : bits < 8 ? float(bits) * 0x1p-10f : normal;
#else
    if (x == 0 || x == 0x7F)
        return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw;
    if (exp == 0)
        raw = ldexpf(static_cast<float>(man), -9);
    else
        raw = ldexpf(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
    return raw * 0.5f;
#endif
}

// Full-scale UE4M3 decode (2x ue4m3_to_fp32) for pairing with hardware E2M1
// conversion (which returns exact half-valued FP4 codes instead of doubled ints).
__host__ __device__ inline float ue4m3_full(uint8_t x) {
#ifdef __CUDA_ARCH__
    unsigned bits = x & 127;
    float normal = __uint_as_float((120u << 23) + (bits << 20));
    return x == 0x7f ? 0.f : bits < 8 ? float(bits) * 0x1p-9f : normal;
#else
    return ue4m3_to_fp32(x) * 2.0f;
#endif
}

// ggml-impl.h:573-610: scalar UE4M3 rounding and saturation. The scalar
// reference uses half-up scaling in the subnormal range and bit-directed
// rounding for normal values, so the CUDA path mirrors those exact steps.
__host__ __device__ inline uint8_t fp32_to_ue4m3(float x) {
    if (!(x > 0.0f))
        return 0;
    if (x > 448.0f)
        x = 448.0f;
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int fp32_exp = int((bits >> 23) & 0xFF) - 127;
    int fp32_man = int((bits >> 20) & 0x7);
    int ue4m3_exp = fp32_exp + 7;
    if (ue4m3_exp <= 0) {
        // Subnormal: value = man * 2^-9, man = round(x * 2^9).
        int man = int(x * 512.0f + 0.5f);
        if (man > 7)
            man = 7;
        if (man < 1)
            return 0;
        return static_cast<uint8_t>(man);
    }
    if (ue4m3_exp >= 15)
        return 0x7E;
    int round_bit = int((bits >> 19) & 1);
    int ue4m3_man = fp32_man + round_bit;
    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ue4m3_exp++;
        if (ue4m3_exp >= 15)
            return 0x7E;
    }
    return static_cast<uint8_t>((ue4m3_exp << 3) | ue4m3_man);
}

// ggml-quants.c:334-345 best_index_mxfp4: choose the code minimizing
// |kvalues[i] * d - x|, keeping the first index on ties.
// Since d >= 0, opposite-sign codes have |k*d - x| = k*d + |x| >= |0*d - x|,
// so only index 0 and the 7 same-sign nonzero codes can ever strictly beat 0.
__host__ __device__ inline uint8_t e2m1_index(float x, float d) {
    int best_index = 0;
    float best_err = fabsf(x);
    int base = x < 0.0f ? 8 : 0;
#pragma unroll
    for (int i = 1; i < 8; i++) {
        int code = base + i;
        float err = fabsf(static_cast<float>(e2m1_value(code)) * d - x);
        if (err < best_err) {
            best_index = code;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(best_index);
}

// ggml-quants.c:381-414 quantize_row_nvfp4_ref applied to one 64-element
// block, with the reference UE4M3 scale encode/decode and tie behavior.
__host__ __device__ inline void quantize_block(const float *x, Block *y) {
    for (int s = 0; s < SUB_BLOCKS; ++s) {
        const float *xb = x + s * SUB;
        float amax = 0.0f;
        for (int j = 0; j < SUB; ++j) {
            if (amax < fabsf(xb[j]))
                amax = fabsf(xb[j]);
        }
        uint8_t ue = fp32_to_ue4m3(amax / 6.0f);
        y->d[s] = ue;
        float d = ue4m3_to_fp32(ue);
        for (int j = 0; j < SUB / 2; ++j) {
            uint8_t x0 = e2m1_index(xb[j], d);
            uint8_t x1 = e2m1_index(xb[SUB / 2 + j], d);
            y->qs[s * (SUB / 2) + j] = static_cast<uint8_t>(x0 | (x1 << 4));
        }
    }
}

// Dequantize one 64-element block in the reference element order:
// element j is the low nibble and element j+8 is the high nibble of each
// 16-element sub-block (ggml-quants.c:406-410).
__host__ __device__ inline void dequantize_block(const Block &x, float *out) {
    for (int s = 0; s < SUB_BLOCKS; ++s) {
        float d = ue4m3_to_fp32(x.d[s]);
        for (int j = 0; j < SUB / 2; ++j) {
            uint8_t byte = x.qs[s * (SUB / 2) + j];
            out[s * SUB + j] = d * static_cast<float>(e2m1_value(byte & 0x0F));
            out[s * SUB + SUB / 2 + j] =
                d * static_cast<float>(e2m1_value((byte >> 4) & 0x0F));
        }
    }
}

// Single-element decode matching ggml-cuda/dequantize.cuh:462-472.
__host__ __device__ inline float value(const Block &x, int i) {
    int sub = i / SUB;
    int in_sub = i % SUB;
    int j = in_sub % (SUB / 2);
    int shift = in_sub >= SUB / 2 ? 4 : 0;
    float d = ue4m3_to_fp32(x.d[sub]);
    uint8_t code = (x.qs[sub * (SUB / 2) + j] >> shift) & 0x0F;
    return d * static_cast<float>(e2m1_value(code));
}

} // namespace nvfp4
