#include "kv.cuh"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int QK = nvfp4::QK;
constexpr int SUB = nvfp4::SUB;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template <class T> T *device_buffer(size_t n) {
    T *p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

struct RefBlock {
    uint8_t d[4];
    uint8_t qs[32];
};
static_assert(sizeof(RefBlock) == 36);

// Independent scalar oracle transcribed from the reference:
// ggml-common.h:1156-1159, ggml-impl.h:555-610, ggml-quants.c:334-345 and
// ggml-quants.c:381-414.
int8_t ref_e2m1(int code) {
    static const int8_t table[16] = {0, 1, 2, 3, 4, 6, 8, 12,
                                     0, -1, -2, -3, -4, -6, -8, -12};
    return table[code & 15];
}

float ref_ue4m3_to_fp32(uint8_t x) {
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
}

uint8_t ref_fp32_to_ue4m3(float x) {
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

uint8_t ref_e2m1_index(float x, float d) {
    int best = 0;
    float best_err = fabsf(static_cast<float>(ref_e2m1(0)) * d - x);
    for (int i = 1; i < 16; i++) {
        float err = fabsf(static_cast<float>(ref_e2m1(i)) * d - x);
        if (err < best_err) {
            best = i;
            best_err = err;
        }
    }
    return static_cast<uint8_t>(best);
}

void ref_quantize_block(const float *x, RefBlock *y) {
    for (int s = 0; s < 4; ++s) {
        const float *xb = x + s * SUB;
        float amax = 0.0f;
        for (int j = 0; j < SUB; ++j)
            if (amax < fabsf(xb[j]))
                amax = fabsf(xb[j]);
        uint8_t ue = ref_fp32_to_ue4m3(amax / 6.0f);
        y->d[s] = ue;
        float d = ref_ue4m3_to_fp32(ue);
        for (int j = 0; j < 8; ++j) {
            uint8_t x0 = ref_e2m1_index(xb[j], d);
            uint8_t x1 = ref_e2m1_index(xb[8 + j], d);
            y->qs[s * 8 + j] = static_cast<uint8_t>(x0 | (x1 << 4));
        }
    }
}

float ref_value(const RefBlock &x, int i) {
    int sub = i / SUB;
    int in_sub = i % SUB;
    int j = in_sub % 8;
    int shift = in_sub >= 8 ? 4 : 0;
    float d = ref_ue4m3_to_fp32(x.d[sub]);
    uint8_t code = (x.qs[sub * 8 + j] >> shift) & 0x0F;
    return d * static_cast<float>(ref_e2m1(code));
}

void fail(const char *what, int i, double got, double ref) {
    fprintf(stderr, "%s[%d]: got %.10g, expected %.10g\n", what, i, got, ref);
    std::exit(1);
}

void fail_hex(const char *what, int i, unsigned got, unsigned ref) {
    fprintf(stderr, "%s[%d]: got 0x%02x, expected 0x%02x\n", what, i, got, ref);
    std::exit(1);
}

bool same_bits(float a, float b) {
    uint32_t x, y;
    memcpy(&x, &a, sizeof(x));
    memcpy(&y, &b, sizeof(y));
    return x == y;
}

__global__ void quantize_blocks(const float *src, nvfp4::Block *dst, int count) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < count)
        nvfp4::quantize_block(src + size_t(b) * QK, dst + b);
}

__global__ void dequantize_blocks(const nvfp4::Block *src, float *dst, int count) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count)
        return;
    float out[QK];
    nvfp4::dequantize_block(src[b], out);
    for (int j = 0; j < QK; ++j)
        dst[size_t(b) * QK + j] = out[j];
}

__global__ void dequantize_values(const nvfp4::Block *src, float *dst, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements)
        dst[i] = nvfp4::value(src[i / QK], i % QK);
}

__global__ void decode_scales(const uint8_t *codes, float *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = nvfp4::ue4m3_to_fp32(codes[i]);
}

__global__ void encode_scales(const float *src, uint8_t *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        dst[i] = nvfp4::fp32_to_ue4m3(src[i]);
}

void test_layout() {
    if (sizeof(nvfp4::Block) != 36)
        fail("block size", 0, sizeof(nvfp4::Block), 36);
    if (offsetof(nvfp4::Block, d) != 0 || offsetof(nvfp4::Block, qs) != 4)
        fail("block field offsets", 0, offsetof(nvfp4::Block, qs), 4);
    if (nvfp4::KV_ROW_BYTES != 288 || nvfp4::KEY_ROW_BYTES != 72 ||
        nvfp4::KEY_STRIDE != 80)
        fail("row layouts", 0, nvfp4::KV_ROW_BYTES, 288);
}

void test_scales() {
    std::vector<uint8_t> codes(256);
    for (int i = 0; i < 256; ++i)
        codes[i] = static_cast<uint8_t>(i);
    auto *dc = device_buffer<uint8_t>(codes.size());
    auto *dv = device_buffer<float>(codes.size());
    check(cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    decode_scales<<<1, 256>>>(dc, dv, 256);
    check(cudaDeviceSynchronize());
    std::vector<float> decoded(256);
    check(cudaMemcpy(decoded.data(), dv, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 256; ++i) {
        float ref = ref_ue4m3_to_fp32(codes[i]);
        if (!same_bits(decoded[i], ref))
            fail("UE4M3 decode", i, decoded[i], ref);
    }

    std::vector<float> inputs;
    auto add = [&](float v) { inputs.push_back(v); };
    // Zero, signs, subnormal edges and half-up boundaries.
    add(0.0f);
    add(-0.0f);
    add(-1.0f);
    add(-1e-30f);
    add(1e-30f);
    add(0.5f / 512.0f);
    add(0.49f / 512.0f);
    add(1.0f / 512.0f);
    add(1.5f / 512.0f);
    add(7.0f / 512.0f);
    add(7.5f / 512.0f);
    const float sub_edges[] = {0.001f, 0.002f, 0.007f, 0.015f, 0.015624f, 0.015625f,
                               0.015626f, 0.0625f, 0.1f, 0.125f, 1.0f, 1.5f, 2.0f,
                               3.0f, 100.0f, 447.9f, 448.0f, 448.1f, 1000.0f};
    for (float v : sub_edges) {
        add(v);
        add(-v);
    }
    // Exhaustive mantissa sweep across each exponent near the limits plus
    // random finite values across the full range.
    for (int exp = -10; exp <= 9; ++exp) {
        for (int man = 0; man < 32; ++man) {
            unsigned bits = unsigned(exp + 127) << 23 | (unsigned(man) << 18);
            float v;
            memcpy(&v, &bits, sizeof(v));
            add(v);
            add(v * 1.0000001f);
            add(v * 0.9999999f);
        }
    }
    std::mt19937 rng(20261219);
    std::uniform_real_distribution<float> dist(-600.0f, 600.0f);
    for (int i = 0; i < 4096; ++i)
        add(dist(rng));
    inputs.push_back(__builtin_inff());
    inputs.push_back(-__builtin_inff());

    auto *di = device_buffer<float>(inputs.size());
    auto *do_ = device_buffer<uint8_t>(inputs.size());
    check(cudaMemcpy(di, inputs.data(), inputs.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    int threads = 256;
    int blocks = int((inputs.size() + threads - 1) / threads);
    encode_scales<<<blocks, threads>>>(di, do_, int(inputs.size()));
    check(cudaDeviceSynchronize());
    std::vector<uint8_t> encoded(inputs.size());
    check(cudaMemcpy(encoded.data(), do_, encoded.size(), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < inputs.size(); ++i) {
        uint8_t ref = ref_fp32_to_ue4m3(inputs[i]);
        if (encoded[i] != ref)
            fail_hex("UE4M3 encode", int(i), encoded[i], ref);
    }
    check(cudaFree(dc));
    check(cudaFree(dv));
    check(cudaFree(di));
    check(cudaFree(do_));
}

void test_dequantize() {
    const uint8_t scales[] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07,
                              0x08, 0x0F, 0x38, 0x40, 0x7E, 0x7F, 0xFF};
    const int scale_count = sizeof(scales) / sizeof(scales[0]);
    const int count = scale_count * 16;
    std::vector<RefBlock> refs(count);
    int b = 0;
    for (int s = 0; s < scale_count; ++s) {
        for (int code = 0; code < 16; ++code) {
            RefBlock &r = refs[b++];
            for (int k = 0; k < 4; ++k)
                r.d[k] = scales[s];
            for (int j = 0; j < 32; ++j)
                r.qs[j] = static_cast<uint8_t>(code | (code << 4));
        }
    }
    // Mixed nibble pattern so high and low halves cannot be swapped.
    {
        RefBlock &r = refs[0];
        for (int j = 0; j < 32; ++j)
            r.qs[j] = static_cast<uint8_t>((j % 16) | (((j + 5) % 16) << 4));
        for (int k = 0; k < 4; ++k)
            r.d[k] = scales[2 + k];
    }
    std::vector<nvfp4::Block> blocks(count);
    memcpy(blocks.data(), refs.data(), sizeof(RefBlock) * count);

    auto *db = device_buffer<nvfp4::Block>(count);
    auto *df = device_buffer<float>(size_t(count) * QK);
    auto *dv = device_buffer<float>(size_t(count) * QK);
    check(cudaMemcpy(db, blocks.data(), sizeof(nvfp4::Block) * count,
                     cudaMemcpyHostToDevice));
    dequantize_blocks<<<(count + 127) / 128, 128>>>(db, df, count);
    dequantize_values<<<(count * QK + 255) / 256, 256>>>(db, dv, count * QK);
    check(cudaDeviceSynchronize());
    std::vector<float> out(size_t(count) * QK), vals(size_t(count) * QK);
    check(cudaMemcpy(out.data(), df, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(vals.data(), dv, vals.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < QK; ++j) {
            float ref = ref_value(refs[i], j);
            float got = out[size_t(i) * QK + j];
            if (!same_bits(got, ref))
                fail("block dequant", i * QK + j, got, ref);
            if (!same_bits(vals[size_t(i) * QK + j], ref))
                fail("value dequant", i * QK + j, vals[size_t(i) * QK + j], ref);
        }
    }
    check(cudaFree(db));
    check(cudaFree(df));
    check(cudaFree(dv));
}

void test_quantize_rows(const char *name, const std::vector<float> &src) {
    if (src.size() % QK != 0)
        fail("row multiple", 0, src.size() % QK, 0);
    const int count = int(src.size() / QK);
    std::vector<RefBlock> refs(count);
    for (int b = 0; b < count; ++b)
        ref_quantize_block(src.data() + size_t(b) * QK, &refs[b]);

    auto *ds = device_buffer<float>(src.size());
    auto *dq = device_buffer<nvfp4::Block>(count);
    auto *df = device_buffer<float>(src.size());
    check(cudaMemcpy(ds, src.data(), src.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
    quantize_blocks<<<(count + 127) / 128, 128>>>(ds, dq, count);
    dequantize_blocks<<<(count + 127) / 128, 128>>>(dq, df, count);
    check(cudaDeviceSynchronize());
    std::vector<nvfp4::Block> got(count);
    std::vector<float> out(src.size());
    check(cudaMemcpy(got.data(), dq, sizeof(nvfp4::Block) * count,
                     cudaMemcpyDeviceToHost));
    check(cudaMemcpy(out.data(), df, out.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (int b = 0; b < count; ++b) {
        if (memcmp(&got[b], &refs[b], sizeof(nvfp4::Block))) {
            fprintf(stderr, "%s block %d differs: d [%02x %02x %02x %02x] vs "
                            "[%02x %02x %02x %02x]\n",
                    name, b, got[b].d[0], got[b].d[1], got[b].d[2], got[b].d[3],
                    refs[b].d[0], refs[b].d[1], refs[b].d[2], refs[b].d[3]);
            for (int j = 0; j < 32; ++j) {
                if (got[b].qs[j] != refs[b].qs[j])
                    fail_hex("qs byte", b * 32 + j, got[b].qs[j], refs[b].qs[j]);
            }
            std::exit(1);
        }
        for (int j = 0; j < QK; ++j) {
            float ref = ref_value(refs[b], j);
            if (!same_bits(out[size_t(b) * QK + j], ref))
                fail("quantized dequant", b * QK + j, out[size_t(b) * QK + j], ref);
        }
    }
    check(cudaFree(ds));
    check(cudaFree(dq));
    check(cudaFree(df));
}

void test_quantize() {
    constexpr float e2m1[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    // Every reachable E2M1 code with a fixed unit scale: amax is 6.0 so the
    // UE4M3 scale is 0x38 (raw 1.0, decode 0.5), and reconstructed values are
    // the table values above. Index 8 is not reachable because the scalar
    // tie rule keeps index 0 for both zeros.
    {
        std::vector<float> row(64);
        for (int s = 0; s < 4; ++s) {
            for (int j = 0; j < 16; ++j) {
                int code = j % 16;
                float v;
                if (code == 0 || code == 8)
                    v = 0.0f;
                else if (code < 8)
                    v = e2m1[code];
                else
                    v = -e2m1[code - 8];
                row[s * 16 + j] = v;
            }
            row[s * 16 + (s * 3) % 16] = 6.0f;
        }
        test_quantize_rows("unit scale E2M1 codes", row);
    }
    // Sub-block scale edges: zero, subnormal, normal, max and beyond max.
    {
        std::vector<float> row(64 * 5, 0.0f);
        const float peaks[] = {0.0f, 6.0f / 512.0f, 6.0f * 3.0f / 512.0f,
                               6.0f * 0.015625f, 6.0f * 448.0f, 2688.0f};
        for (int b = 0; b < 4; ++b) {
            for (int s = 0; s < 4; ++s) {
                float peak = peaks[(b + s) % 5];
                for (int j = 0; j < 16; ++j) {
                    float t = (j - 7.5f) / 7.5f;
                    row[size_t(b) * QK + s * SUB + j] = peak * t;
                }
            }
        }
        // Exact halfway rounding cases and near-zero negatives.
        for (int b = 1; b < 5; ++b) {
            for (int j = 0; j < 64; ++j)
                row[size_t(b) * QK + j] = row[j];
        }
        row[0] = 6.0f;
        row[1] = 0.25f;  // midpoint between codes 0 and 1: keeps code 0
        row[2] = 0.75f;  // midpoint between codes 1 and 2: keeps code 1
        row[8] = -0.1f;  // negative rounding to zero keeps code 0
        row[9] = -0.25f; // negative tie between 0 and -0.5 keeps code 0
        row[10] = -0.3f; // negative rounds to code 9 (-0.5)
        row[16] = 6.0f;
        row[17] = 0.0f;
        for (int j = 18; j < 32; ++j)
            row[j] = -row[j];
        test_quantize_rows("scale edges and ties", row);
    }
    // Random rows across multiple magnitudes, mixed scales per sub-block,
    // and row lengths crossing 64-element block boundaries.
    {
        std::mt19937 rng(11939);
        std::normal_distribution<float> normal;
        for (int nblocks : {1, 2, 8, 32}) {
            std::vector<float> row(size_t(nblocks) * QK);
            for (int b = 0; b < nblocks; ++b) {
                float magnitude = std::pow(2.0f, float(b % 11) - 6.0f);
                for (int s = 0; s < 4; ++s) {
                    float scale = magnitude * (1.0f + float(s) * 1.7f);
                    for (int j = 0; j < 16; ++j) {
                        float v = normal(rng) * scale;
                        if ((j + b) % 13 == 0)
                            v = 0.0f;
                        row[size_t(b) * QK + s * SUB + j] = v;
                    }
                }
            }
            test_quantize_rows("random row", row);
        }
    }
    // Every 16-element boundary gets its own scale; verify distinct bytes.
    {
        std::vector<float> row(64 * 4);
        for (int i = 0; i < 256; ++i)
            row[i] = float(i % 17) * 0.125f * (i % 2 ? -1.0f : 1.0f);
        test_quantize_rows("sub-block boundaries", row);
    }
}

} // namespace

int main() {
    test_layout();
    test_scales();
    test_dequantize();
    test_quantize();
    printf("test_nvfp4: layout 36 bytes, scales 256, E2M1 codes 16, random rows exact\n");
    return 0;
}
