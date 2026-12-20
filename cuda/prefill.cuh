#pragma once
#include "ops.cuh"
#include "fp4.cuh"
#include <cstddef>
#include <cublas_v2.h>
#include <iterator>
#include <type_traits>

// Checkpoint placement always follows the original window boundaries.
constexpr int CHUNK = 2 * WINDOW;
constexpr int prefill_span(int start, int left) {
    return start && left >= CHUNK ? CHUNK : std::min(left, WINDOW);
}

constexpr bool valid_prefill_end(int start, int n, int end, bool scores) {
    return end == start + prefill_span(start, n - start) ||
           (!start && !scores && n >= CHUNK && n / WINDOW % 2 == 0 && end == CHUNK);
}

// If an original checkpoint falls inside a joined block, take the three
// unfiltered taps from the projection while that buffer is still live.
__global__ void save_taps(const BF *proj, float *history, int width) {
    int channel = blockIdx.x * 256 + threadIdx.x;
    history[blockIdx.y * CONV + channel] = float(proj[(WINDOW - 3 + blockIdx.y) * width + channel]);
}

inline cudaError_t prefill_recurrence(const GdpInput *input, const float *v,
                                      const GdpCoefficients *coeff, float *state, float *out, int n,
                                      float *mid, cudaStream_t stream) {
    if (mid) {
        prompt_recurrent<<<dim3(8, 24), 64, 0, stream>>>(input, v, coeff, state, out, WINDOW);
        if (auto rc = cudaMemcpyAsync(mid, state, GDP_SIZE * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream))
            return rc;
        input += WINDOW * 24;
        coeff += WINDOW * 24;
        v += WINDOW * V;
        out += WINDOW * 1536;
        n -= WINDOW;
    }
    prompt_recurrent<<<dim3(8, 24), 64, 0, stream>>>(input, v, coeff, state, out, n);
    return cudaSuccess;
}

// Only the recurrence runs off the main stream. It consumes the convolution
// buffers, not the pre-mixer shortcut used by the routed expert projections.
struct GdpStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;
    GdpStream() = default;
    GdpStream(const GdpStream &) = delete;
    GdpStream &operator=(const GdpStream &) = delete;
    ~GdpStream() {
        if (ready)
            cudaEventDestroy(ready);
        if (done)
            cudaEventDestroy(done);
        if (stream)
            cudaStreamDestroy(stream);
    }
    cudaError_t open() {
        if (auto rc = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))
            return rc;
        if (auto rc = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming))
            return rc;
        return cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    }
    cudaError_t start(const GdpInput *input, const float *v, const GdpCoefficients *coeff,
                      float *state, float *out, int n, float *mid = nullptr) {
        if (auto rc = cudaEventRecord(ready, cudaStreamPerThread))
            return rc;
        if (auto rc = cudaStreamWaitEvent(stream, ready))
            return rc;
        if (auto rc = prefill_recurrence(input, v, coeff, state, out, n, mid, stream))
            return rc;
        return cudaEventRecord(done, stream);
    }
    cudaError_t join() { return cudaStreamWaitEvent(cudaStreamPerThread, done); }
};

// Each lane owns the same coordinates as norm<D>. Feed the next projection
// from registers after rounding all three updated residuals to BF16.
template <bool Pack = false>
__global__ void prompt_stream(BF *streams, const BF *write, const BF *keep, const BF *update,
                              const BF *extra, const BF *read, const BF *weight, BF *input, bool mx,
                              const BF *route_read, const BF *route_weight, BF *shortcut,
                              Nvfp4 low = {}) {
    int row = blockIdx.x;
    streams += row * 3 * D;
    // These logits are layer weights, independent of the coordinate. Read
    // them before writing streams so aliasing cannot force repeated sigmoids
    // in the unrolled loop. Only the two reader coefficients round to BF16.
    struct Gates {
        float write, keep, read, route;
    };
    auto coefficients = [&](int s) {
        return Gates{2 * sigmoid(float(write[s])), 1 - 0.1f * sigmoid(-float(keep[s])),
                     read ? bf(sigmoid(float(read[s]))) : 0.f,
                     route_read ? bf(sigmoid(float(route_read[s]))) : 0.f};
    };
    Gates gates[3];
    if constexpr (Pack) {
#pragma unroll
        for (int s = 0; s < 3; s++)
            gates[s] = coefficients(s);
    }
    float x[D / 256], y[D / 256], sum = 0, route_sum = 0;
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = j * 256 + threadIdx.x, idx = row * D + i;
        float u = float(update[idx]) + (extra ? float(extra[idx]) : 0.f);
        float value = 0, route = 0;
#pragma unroll
        for (int s = 0; s < 3; s++) {
            auto c = Pack ? gates[s] : coefficients(s);
            float v = bf(fmaf(u, c.write, c.keep * float(streams[s * D + i])));
            streams[s * D + i] = BF(v);
            if (read)
                value = fmaf(c.read, v, value);
            if (route_read)
                route = fmaf(c.route, v, route);
        }
        x[j] = bf(value);
        sum = fmaf(x[j], x[j], sum);
        if (route_read) {
            y[j] = bf(route);
            route_sum = fmaf(y[j], y[j], route_sum);
        }
    }
    if (!read)
        return;
    float inv = rsqrtf(reduce(sum) / D + 1.e-5f);
    float route_inv = route_read ? rsqrtf(reduce(route_sum) / D + 1.e-5f) : 0.f;
    __shared__ __align__(16) BF normalized[D];
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = j * 256 + threadIdx.x;
        float result = bf(x[j] * inv * float(weight[i]));
        BF v = BF(mx ? warp_mx(result) : result);
        if constexpr (Pack)
            normalized[i] = v;
        if (!Pack || input)
            input[row * D + i] = v;
        if (route_read)
            shortcut[row * D + i] = BF(y[j] * route_inv * float(route_weight[i]));
    }
    if constexpr (Pack) {
        // Keep the BF16 boundary, then give one lane each consecutive group
        // of 16. Use the same scale swizzle and FP4 conversion as pack_fp4.
        static_assert(D % 256 == 0 && D / 16 <= 256);
        __syncthreads();
        int t = threadIdx.x;
        if (t < D / 16)
            pack_fp4_block<4, false, false>(normalized + 16 * t, low, D, row * (D / 16) + t);
    }
}

// Supplying low prepares the next D-wide FP4 projection. Mixer gates and
// attention K/V also consume the BF16 row; the two FFN kinds need only FP4.
inline Nvfp4 prepare_prompt_stream(int n, BF *streams, const BF *write, const BF *keep,
                                   const BF *update, const BF *extra, const BF *read,
                                   const BF *weight, BF *input, char next, const BF *route_read,
                                   const BF *route_weight, BF *shortcut, uint8_t *low = nullptr) {
    if (low && read) {
        auto out = fp4_layout(low, n, D);
        BF *side = next == 'E' || next == '-' ? nullptr : input;
        prompt_stream<true><<<n, 256>>>(streams, write, keep, update, extra, read, weight, side,
                                        next != 'M', route_read, route_weight, shortcut, out);
        return out;
    }
    prompt_stream<<<n, 256>>>(streams, write, keep, update, extra, read, weight, input, next != 'M',
                              route_read, route_weight, shortcut);
    return {};
}

// Dense and shared FFNs go directly from one GEMM buffer to the next.
__global__ void prompt_activation(const BF *projected, BF *input) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    input[i] = BF(warp_mx(activation<false>(float(projected[i]))));
}

__global__ void prompt_gate(const float *mixed, const BF *gate, const BF *weight, BF *out) {
    int i = blockIdx.x * 64 + threadIdx.x;
    float g = float(gate[i]);
    float y = mixed[i] * g * sigmoid(g);
    out[i] = BF(y * rsqrtf(reduce(y * y) / 64 + 1.e-5f) * float(weight[i % 1536]));
}

// The last three unfiltered rows carry over to the next block or decode step.
__global__ void prompt_conv(const BF *proj, float *out, float *history, const BF *w, int n,
                            int width, const float *prev = nullptr) {
    int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    int i = t * width + c;
    float z = convolve_row(proj, t, c, width, n, w + c * 4, history, prev);
    out[i] = bf(z * sigmoid(z));
}

// Each pair of tensor-core tiles consumes up to 16 assignments to the same expert.
// A new expert can cost one tile. Each additional tile for that expert
// requires another full group of assignments.
constexpr int group_limit(int n, int width = 16) {
    return 10 * n <= 512 ? 10 * n : 512 + (10 * n - 512) / width;
}
struct Group {
    int expert, begin, count;
};
struct Groups {
    Group tiles[group_limit(CHUNK)];
    int slots[10 * CHUNK];
    int size;
};

template <int Width = 16> __global__ void group_routes(const Route *routes, Groups *g, int n) {
    static_assert(Width == 16 || Width == 32);
    __shared__ int counts[512], starts[512], tile[512];
    int t = threadIdx.x;
    counts[t] = 0;
    __syncthreads();
    for (int i = t; i < 10 * n; i += 512)
        atomicAdd(&counts[routes[i / 10].id[i % 10]], 1);
    __syncthreads();
    // Prefix sum of the number of assignments and the number of tiles.
    int a = counts[t], b = (a + Width - 1) / Width;
    starts[t] = a;
    tile[t] = b;
    __syncthreads();
    for (int d = 1; d < 512; d *= 2) {
        if (t >= d) {
            a += starts[t - d];
            b += tile[t - d];
        }
        __syncthreads();
        starts[t] = a;
        tile[t] = b;
        __syncthreads();
    }
    if (t == 511)
        g->size = b;
    int offset = a - counts[t], first = b - (counts[t] + Width - 1) / Width;
    for (int j = 0; j < counts[t]; j += Width)
        g->tiles[first + j / Width] = {t, offset + j, min(Width, counts[t] - j)};
    starts[t] = offset;
    __syncthreads();
    for (int i = t; i < 10 * n; i += 512) {
        int e = routes[i / 10].id[i % 10];
        g->slots[atomicAdd(&starts[e], 1)] = i;
    }
}

__device__ inline unsigned expert_pair(const uint8_t *w, int index, float scale) {
    auto pair = __hmul2(fp4_pair(w[index]), __float2bfloat162_rn(scale));
    unsigned bits;
    memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

// Store the first projection directly as BF16 after the same two BF16
// roundings as expert_mv + relu2. W2 is rounded before the FP32 reduction.
template <bool Second> __device__ inline BF expert_output(float x) {
    if constexpr (Second)
        return BF(x);
    else
        return BF(activation<true>(bf(x)));
}

// The fallback BF16 path needs adjacent words within the same MX group.
// Undo the 4x4 word transpose used by the native FP4 path in registers.
__device__ inline void unpack_group(const uint8_t *ptr, int sub, uint8_t *dst) {
    uint4 p;
    memcpy(&p, __builtin_assume_aligned(ptr, 16), 16);
    auto swap = [&](unsigned &x, unsigned &y, int bit) {
        unsigned t = __shfl_xor_sync(0xffffffff, (sub & bit) ? x : y, bit);
        x = (sub & bit) ? t : x;
        y = (sub & bit) ? y : t;
    };
    swap(p.x, p.y, 1);
    swap(p.z, p.w, 1);
    swap(p.x, p.z, 2);
    swap(p.y, p.w, 2);
    memcpy(dst, &p, 16);
}

// Transpose four packed bytes from each of four row pairs into one word per pair.
__device__ __forceinline__ void w2_words(unsigned (&v)[4]) {
    unsigned a = __byte_perm(v[0], v[1], 0x5140), b = __byte_perm(v[0], v[1], 0x7362);
    unsigned c = __byte_perm(v[2], v[3], 0x5140), d = __byte_perm(v[2], v[3], 0x7362);
    v[0] = __byte_perm(a, c, 0x5410);
    v[1] = __byte_perm(a, c, 0x7632);
    v[2] = __byte_perm(b, d, 0x5410);
    v[3] = __byte_perm(b, d, 0x7632);
}

template <bool Mx>
__device__ __forceinline__ void w2_fragments(const uint8_t *w, uint4 &a, uint4 &b) {
    // Pad the four planes for the different BF16 and MXFP4 group strides.
    __shared__ uint2 tile[4][Mx ? 148 : 145];
    int t = threadIdx.x, pair = t / 4, sub = t % 4;
    auto src = reinterpret_cast<const unsigned *>(w);
    unsigned lo[4], hi[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        unsigned even = src[2 * p * (sparse_w2::panel_bytes / 4) + t];
        unsigned odd = src[(2 * p + 1) * (sparse_w2::panel_bytes / 4) + t];
        lo[p] = (even & 0x0f0f0f0fu) | ((odd & 0x0f0f0f0fu) << 4);
        hi[p] = ((even & 0xf0f0f0f0u) >> 4) | (odd & 0xf0f0f0f0u);
    }
    w2_words(lo);
    w2_words(hi);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p++)
        tile[p][t % 8 * 18 + t / 8] = make_uint2(lo[p], hi[p]);
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; p++) {
        int group = Mx ? p * 4 + sub : sub * 4 + p;
        uint2 words = tile[pair % 4][pair / 4 * 18 + group];
        lo[p] = words.x;
        hi[p] = words.y;
    }
    memcpy(&a, lo, 16);
    memcpy(&b, hi, 16);
}

// Each warp multiplies 16 weight rows by two groups of 8 activations.
// Both groups reuse the dequantized weights, with no change in K order.
template <bool Second, bool Columns = false>
__global__ void grouped_mv(const uint8_t *w, const uint8_t *scales, const BF *x,
                           const Groups *groups, BF *out, int rows, int cols) {
    if (blockIdx.y >= groups->size)
        return;
    Group g = groups->tiles[blockIdx.y];
    int lane = threadIdx.x % 32, sub = lane % 4, r = lane / 4;
    int tile = blockIdx.z * gridDim.x + blockIdx.x;
    int row = tile * 64 + (threadIdx.x / 32) * 16 + r;
    int index = g.expert * rows + row;
    const BF *inputs[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int slot = r + 8 * j < g.count ? groups->slots[g.begin + r + 8 * j] : 0;
        inputs[j] = x + (Second ? slot : slot / 10) * cols;
    }
    w += Columns ? size_t(index - row % 64) * (cols / 2) : size_t(index - r) * (cols / 2) + r * 64;
    scales += (index - r) * (cols / 32) + r * 4;
    float v[2][4] = {};
    // Four consecutive lanes cover 128 coordinates. Give each lane a
    // contiguous group of 32 for 128-bit weight loads; apply the same
    // permutation to the activation fragments before MMA.
#pragma unroll 1
    for (int i = 0; i < cols; i += 128) {
        int base = i + sub * 32;
        float s0 = ue8m0(scales[i / 4 + sub]), s1 = ue8m0(scales[8 * (cols / 32) + i / 4 + sub]);
        alignas(16) uint8_t lo[16], hi[16];
        if constexpr (Columns) {
            uint4 a, b;
            w2_fragments<false>(w + i * 4, a, b);
            memcpy(lo, &a, 16);
            memcpy(hi, &b, 16);
        } else {
            unpack_group(w + i * 4 + sub * 16, sub, lo);
            unpack_group(w + i * 4 + sub * 16 + 4 * cols, sub, hi);
        }
        alignas(16) unsigned in[2][16];
#pragma unroll
        for (int j = 0; j < 2; j++)
            memcpy(in[j], __builtin_assume_aligned(inputs[j] + base, 16), sizeof(in[j]));
#pragma unroll
        for (int p = 0; p < 8; p++) {
            unsigned a0 = expert_pair(lo, 2 * p, s0), a1 = expert_pair(hi, 2 * p, s1);
            unsigned a2 = expert_pair(lo, 2 * p + 1, s0), a3 = expert_pair(hi, 2 * p + 1, s1);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(v[j][0]), "+f"(v[j][1]), "+f"(v[j][2]), "+f"(v[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(in[j][2 * p]), "r"(in[j][2 * p + 1]));
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
#pragma unroll
        for (int k = 0; k < 2; k++) {
            int assignment = 8 * j + 2 * sub + k;
            if (assignment < g.count) {
                int dst = groups->slots[g.begin + assignment] * rows + row;
                out[dst] = expert_output<Second>(v[j][k]);
                out[dst + 8] = expert_output<Second>(v[j][k + 2]);
            }
        }
    }
}

constexpr __host__ __device__ int expert_pitch(int cols) {
    return (cols / 2 + cols / 32 + 15) & ~15;
}

// A 128-element stripe holds four 32-element blocks. Transpose the four
// 32-bit words in each block to give each MMA lane a single 128-bit load.
template <int Cols> __global__ void quant_expert(const BF *x, uint8_t *out) {
    int pair = blockIdx.x * 128 + threadIdx.x;
    int row = pair / (Cols / 2), i = pair % (Cols / 2);
    out += row * expert_pitch(Cols);
    float a = float(x[2 * pair]), b = float(x[2 * pair + 1]);
    float peak = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
    for (int d = 8; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    unsigned e = (__float_as_uint(peak / 6.f) + 0x7fffffU) >> 23;
    if (!(i % 16))
        out[Cols / 2 + i / 16] = e;
    float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
    int dst = (i & ~63) + (i / 4 % 4) * 16 + (i / 16 % 4) * 4 + i % 4;
    out[dst] = __nv_fp4x2_e2m1(make_float2(a * inv, b * inv)).__x;
}

__device__ inline uint4 expert_fragment(const uint8_t *ptr) {
    uint4 p;
    memcpy(&p, __builtin_assume_aligned(ptr, 16), 16);
    return p;
}

template <bool Second, bool Fixed = false, int width = 16, bool Linear = false, bool Vector = false,
          bool Columns = false>
__global__ void grouped_fp4(const uint8_t *w, const uint8_t *scales, const uint8_t *x,
                            const Groups *groups, std::conditional_t<Second, BF, uint8_t> *out,
                            int rows, int cols) {
    if constexpr (Fixed) {
        rows = Second ? 768 : 4096;
        cols = Second ? 4096 : 768;
    }
    if (blockIdx.y >= groups->size)
        return;
    Group g = groups->tiles[blockIdx.y];
    int lane = threadIdx.x % 32, sub = lane % 4, r = lane / 4;
    int tile = blockIdx.z * gridDim.x + blockIdx.x;
    int row = tile * 64 + (threadIdx.x / 32) * 16 + r;
    int index = g.expert * rows + row;
    static_assert(width == 16 || width == 32);
    const uint8_t *inputs[width / 8];
#pragma unroll
    for (int j = 0; j < width / 8; j++) {
        // W1 can store the packed intermediate in expert order. W2 then
        // streams consecutive rows; only its final output needs scattering.
        int offset = g.begin + r + 8 * j;
        int slot = r + 8 * j < g.count ? (Second && Linear ? offset : groups->slots[offset]) : 0;
        inputs[j] = x + (Second ? slot : slot / 10) * expert_pitch(cols);
    }
    w += Columns ? size_t(index - row % 64) * (cols / 2) : size_t(index - r) * (cols / 2) + r * 64;
    scales += (index - r) * (cols / 32) + r * 4;
    float v[width / 8][4] = {};
#pragma unroll 2
    for (int i = 0; i < cols; i += 128) {
        int q = i * 4 + sub * 16;
        // Lanes 0 and 1 supply the low/high eight weight rows respectively.
        unsigned sa;
        const auto *factor = scales + i / 4 + (sub % 2) * 8 * (cols / 32);
        // Aligned panels contain four UE8M0 scales per 128-column stripe.
        if constexpr (Fixed)
            memcpy(&sa, __builtin_assume_aligned(factor, 4), 4);
        else
            memcpy(&sa, factor, 4);
        uint4 a, b;
        if constexpr (Columns)
            w2_fragments<true>(w + i * 4, a, b);
        else {
            a = expert_fragment(w + q);
            b = expert_fragment(w + q + 4 * cols);
        }
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
            uint4 u;
            unsigned sb;
            const uint8_t *in = inputs[j];
            memcpy(&u, __builtin_assume_aligned(in + i / 2 + sub * 16, 16), 16);
            if constexpr (Fixed)
                memcpy(&sb, __builtin_assume_aligned(in + cols / 2 + i / 32, 4), 4);
            else
                memcpy(&sb, in + cols / 2 + i / 32, 4);
            asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1."
                "e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
                : "+f"(v[j][0]), "+f"(v[j][1]), "+f"(v[j][2]), "+f"(v[j][3])
                : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(u.x), "r"(u.y), "r"(sa), "r"(sb));
            asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1."
                "e2m1.f32.ue8m0 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {2,0}, {%11}, {2,0};"
                : "+f"(v[j][0]), "+f"(v[j][1]), "+f"(v[j][2]), "+f"(v[j][3])
                : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(u.z), "r"(u.w), "r"(sa), "r"(sb));
        }
    }
    if constexpr (!Second || Vector) {
        // Transpose the fragments in shared memory for either W1 packing
        // or contiguous 16-byte writes to the original W2 routing slots.
        __shared__ __align__(16) BF temp[width][72];
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int assignment = 8 * j + 2 * sub + k;
                temp[assignment][row % 64] = expert_output<Second>(v[j][k]);
                temp[assignment][row % 64 + 8] = expert_output<Second>(v[j][k + 2]);
            }
        }
        __syncthreads();
        if constexpr (Second) {
#pragma unroll
            for (int assign = threadIdx.x / 8; assign < width; assign += 16) {
                if (assign >= g.count)
                    return;
                int col = threadIdx.x % 8 * 8;
                int dst = groups->slots[g.begin + assign] * rows + tile * 64 + col;
                memcpy(__builtin_assume_aligned(out + dst, 16),
                       __builtin_assume_aligned(temp[assign] + col, 16), 16);
            }
        } else {
#pragma unroll
            for (int assign = threadIdx.x / 8; assign < width; assign += 16) {
                if (assign >= g.count)
                    return;
                int l = threadIdx.x % 8;
                float data[8], peak = 0;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    data[i] = float(temp[assign][l * 8 + i]);
                    peak = fmaxf(peak, data[i]);
                }
                unsigned mask = 0xfu << (lane & ~3);
                for (int b = 2; b; b /= 2)
                    peak = fmaxf(peak, __shfl_xor_sync(mask, peak, b));
                unsigned e = (__float_as_uint(peak / 6.f) + 0x7fffffU) >> 23;
                float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
                unsigned bits = 0;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    auto pair = make_float2(data[2 * i] * inv, data[2 * i + 1] * inv);
                    bits |= unsigned(__nv_fp4x2_e2m1(pair).__x) << (i * 8);
                }
                int slot = Linear ? g.begin + assign : groups->slots[g.begin + assign];
                uint8_t *base = out + slot * expert_pitch(rows);
                if (!(l % 4))
                    base[rows / 2 + tile * 2 + l / 4] = e;
                int dst = tile / 2 * 64 + (l % 4) * 16 + (tile % 2) * 8 + (l / 4) * 4;
                memcpy(__builtin_assume_aligned(base + dst, 4), &bits, 4);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int assignment = 8 * j + 2 * sub + k;
                if (assignment < g.count) {
                    int dst = groups->slots[g.begin + assignment] * rows + row;
                    out[dst] = expert_output<Second>(v[j][k]);
                    out[dst + 8] = expert_output<Second>(v[j][k + 2]);
                }
            }
        }
    }
}

// The benchmark and the engine use the same dispatch. Keep the original
// grid and runtime dimensions for variant zero. Width 32 is synthetic only.
namespace prefill_trial {
constexpr int grid[] = {4, 8, 16, 8, 16, 32, 64, 16, 16, 16};
constexpr int width(int v) { return v == 3 || v == 4 ? 32 : 16; }
constexpr bool linear(int v) { return v == 7 || v == 9; }
constexpr bool vector(int v) { return v == 8 || v == 9; }

template <bool Columns = false>
inline void project(int v, int n, const uint8_t *w1, const uint8_t *s1, const uint8_t *w2,
                    const uint8_t *s2, const uint8_t *x, const Groups *groups, uint8_t *mid,
                    BF *y) {
    int a = grid[v], tiles = group_limit(n, width(v));
    dim3 up(a, tiles, 64 / a), down(12, tiles);
    auto pair = [&](auto fixed, auto count, auto ordered, auto packed) {
        grouped_fp4<false, decltype(fixed)::value, decltype(count)::value, decltype(ordered)::value>
            <<<up, 128>>>(w1, s1, x, groups, mid, 4096, 768);
        grouped_fp4<true, decltype(fixed)::value, decltype(count)::value, decltype(ordered)::value,
                    decltype(packed)::value, Columns><<<down, 128>>>(w2, s2, mid, groups, y, 768, 4096);
    };
    constexpr std::false_type off;
    constexpr std::true_type on;
    constexpr std::integral_constant<int, 16> normal;
    if (!v)
        pair(off, normal, off, off);
    else if (width(v) == 32)
        pair(on, std::integral_constant<int, 32>{}, off, off);
    else if (linear(v) && vector(v))
        pair(on, normal, on, on);
    else if (linear(v))
        pair(on, normal, on, off);
    else if (vector(v))
        pair(on, normal, off, on);
    else
        pair(on, normal, off, off);
}

// GB10 default: keep W1 at L2-friendly grid (4, tiles, 16) while enabling
// fixed dimensions, expert-ordered intermediate packing, and vectorized W2 stores.
template <bool Columns = false>
inline void project_gb10(int n, const uint8_t *w1, const uint8_t *s1, const uint8_t *w2,
                         const uint8_t *s2, const uint8_t *x, const Groups *groups, uint8_t *mid,
                         BF *y) {
    int tiles = group_limit(n, 16);
    grouped_fp4<false, true, 16, true><<<dim3(4, tiles, 16), 128>>>(w1, s1, x, groups, mid, 4096,
                                                                    768);
    grouped_fp4<true, true, 16, true, true, Columns><<<dim3(12, tiles), 128>>>(w2, s2, mid, groups,
                                                                               y, 768, 4096);
}
} // namespace prefill_trial

template <int N> struct alignas(16) Rows {
    // Residuals have already been rounded to BF16 by write_stream.
    std::conditional_t<N == CHUNK, BF, float> streams[N * 3 * D];
    float x[N * D], update[N * D], shortcut[N * D], extra[N * D];
    float q[N * 4096], k[N * K], v[N * V], gate[N * 1536];
    float dt[N * 24], beta[N * 72], mixed[N * 4096];
    float ff[N * 12288], router[N * 512], latent[N * 768];
    std::conditional_t<N == CHUNK, BF, float> intermediate[N * 10 * 4096];
    // Both block paths store W2 in Prompt::result. Only decoding needs a bank.
    std::conditional_t<N == CHUNK, std::nullptr_t, float[N * 10 * 768]> bank;
    Route route[N];
};
constexpr int ATTN_TILE = 64;
struct Prompt {
    uint32_t ids[CONTEXT];
    Rows<CHUNK> rows;
    alignas(256) BF input[CHUNK * 12288], result[CHUNK * 12288];
    BF update[CHUNK * D], shortcut[CHUNK * D];
    Groups groups;
    GdpCoefficients coeff[CHUNK * 24];
    GdpInput gdp[CHUNK * 24];
    float scores[ATTN_TILE * 16 * WINDOW];
    BF probabilities[ATTN_TILE * 16 * WINDOW];
    alignas(256) uint8_t low[fp4_bytes(CHUNK, 12288)];
    alignas(256) uint8_t workspace[LT_WORKSPACE];
};
static_assert(offsetof(Prompt, input) % 256 == 0 && offsetof(Prompt, result) % 256 == 0);
static_assert(offsetof(Prompt, update) % 256 == 0 && offsetof(Prompt, shortcut) % 256 == 0);

template <class T, class U> __global__ void cast_rows(const T *x, U *y, int count) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < count)
        y[i] = U(x[i]);
}

__global__ void causal_softmax(const float *scores, BF *p, int first, int width) {
    int last = first + blockIdx.x / 16;
    scores += blockIdx.x * width;
    p += blockIdx.x * width;
    float v[WINDOW / 256], high = -INFINITY, sum = 0;
#pragma unroll
    for (int i = threadIdx.x; i < WINDOW; i += 256) {
        if (i >= width)
            continue;
        float s = i <= last ? scores[i] : -INFINITY;
        high = fmaxf(high, s);
        v[i / 256] = s;
    }
    high = reduce<true>(high);
#pragma unroll
    for (int i = threadIdx.x; i < WINDOW; i += 256) {
        if (i >= width)
            continue;
        float s = expf(v[i / 256] - high);
        sum += s;
        v[i / 256] = s;
    }
    sum = 1.f / reduce(sum);
#pragma unroll
    for (int i = threadIdx.x; i < WINDOW; i += 256)
        if (i < width)
            p[i] = BF(v[i / 256] * sum);
}

// Row-major activations and weights are already column-major transposes.
// Reuse a single packed input for all projections of the same normalized row.
struct Gemm {
    cublasHandle_t handle;
    Prompt *p;
    int n;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    cublasLtHandle_t lt = nullptr;
    Nvfp4 low_input;
    void quantize(int k) { low_input = pack_fp4<4>(p->input, p->low, n, k); }
    void low_project(Nvfp4 w, float *out, int rows, int k, BF *dst) {
        if (status == CUBLAS_STATUS_SUCCESS)
            status = fp4_gemm(lt, p->workspace, w, low_input, dst, rows, n, k);
        if (out && status == CUBLAS_STATUS_SUCCESS)
            cast_rows<<<rows * n / 256, 256>>>(p->result, out, rows * n);
    }
    // Keep only a band of queries live. K and V are already rounded to E4M3;
    // round probabilities to BF16 only after the stable FP32 softmax. A
    // resumed suffix within WINDOW attends over prefix + n cached keys; row
    // r's causal last key is prefix + t + r (causal_softmax first).
    template <class T> void attend(const BF *q, const T *kv, BF *mixed, int prefix = 0) {
        auto *cache = p->result + CHUNK * 4096;
        int total = prefix + n;
        if constexpr (std::is_same_v<T, uint8_t>) {
            int count = total * 512;
            dequantize_kv_nvfp4<<<(count + 255) / 256, 256>>>(kv, cache, count);
        } else {
            cast_rows<<<total * 2, 256>>>(kv, cache, total * 512);
        }
        float scale = 0.0625f, one = 1, zero = 0;
        for (int t = 0; t < n && status == CUBLAS_STATUS_SUCCESS; t += ATTN_TILE) {
            int width = std::min(n, t + ATTN_TILE), count = (width - t) * 16;
            int keys = prefix + width;
            status =
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, keys, count, 256, &scale, cache,
                             CUDA_R_16BF, 512, q + t * 4096, CUDA_R_16BF, 256, &zero, p->scores,
                             CUDA_R_32F, keys, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_SUCCESS)
                return;
            causal_softmax<<<count, 256>>>(p->scores, p->probabilities, prefix + t, keys);
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 256, count, keys, &one,
                                  cache + 256, CUDA_R_16BF, 512, p->probabilities, CUDA_R_16BF,
                                  keys, &zero, mixed + t * 4096, CUDA_R_16BF, 256,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
    }
    void input(const float *x, int k) {
        cast_rows<<<(k * n + 255) / 256, 256>>>(x, p->input, n * k);
    }
    void project(const BF *w, float *out, int rows, int k, bool full = false, BF *dst = nullptr,
                 const BF *src = nullptr) {
        if (status != CUBLAS_STATUS_SUCCESS)
            return;
        float alpha = 1, beta = 0;
        // On GB10 cuBLAS changes the reduction for the 4-column DSA weights
        // and 24-column GDP decay when n doubles. Keep their original shapes.
        int step = rows <= 24 ? WINDOW : n;
        for (int i = 0; i < n && status == CUBLAS_STATUS_SUCCESS; i += step) {
            void *result = full ? static_cast<void *>(out + i * rows)
                                : static_cast<void *>((dst ? dst : p->result) + i * rows);
            status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, std::min(n - i, step), k,
                                  &alpha, w, CUDA_R_16BF, k, (src ? src : p->input) + i * k,
                                  CUDA_R_16BF, k, &beta, result, full ? CUDA_R_32F : CUDA_R_16BF,
                                  rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        }
        if (!full && out && status == CUBLAS_STATUS_SUCCESS)
            cast_rows<<<(rows * n + 255) / 256, 256>>>(p->result, out, n * rows);
    }
};
