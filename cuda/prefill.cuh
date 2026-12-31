#pragma once
#include "ops.cuh"
#include "fp4.cuh"
#include "mx8.cuh"
#include <array>
#include <cstddef>
#include <cublas_v2.h>
#include <iterator>
#include <type_traits>

// Checkpoint placement always follows the original window boundaries.
constexpr int PAIR_ROWS = 2 * WINDOW;
constexpr int CHUNK = CONTEXT == 270336 ? 4 * WINDOW : PAIR_ROWS;
// The wide kernels give the same rows as the original ones. They pay off from a
// few hundred rows. A paired cold pass is always longer.
constexpr int COLD_ROWS = 256;
constexpr bool cold_pass(int n, bool = false) { return CHUNK > PAIR_ROWS && n >= COLD_ROWS; }
// At most three internal boundaries in one forward pass. A null entry
// means the original plan does not retain this window.
template <class T> using Midpoints = std::array<T *, 3>;
static_assert(CHUNK / WINDOW <= 1 + Midpoints<float>{}.size());
// A pass that starts inside a window first takes lead rows to its boundary; other
// passes have no lead. Row of internal boundary i:
constexpr int window_edge(int lead, int i) { return (lead ? lead : WINDOW) + i * WINDOW; }
// The rows before the first boundary, or 0 if the pass does not cross it.
constexpr int prefill_lead(int start, int rows) {
    int lead = (WINDOW - start % WINDOW) % WINDOW;
    return lead < rows ? lead : 0;
}
constexpr int prefill_span(int start, int left) {
    // Finish the saved partial window before starting any paired pass.
    // In particular, never mix a resumed dense suffix with sparse queries.
    if (start % WINDOW)
        return std::min(left, WINDOW - start % WINDOW);
    return start && left >= PAIR_ROWS ? PAIR_ROWS : std::min(left, WINDOW);
}

constexpr bool valid_prefill_end(int start, int n, int end, bool scores, bool wide = true) {
    if (end == start + prefill_span(start, n - start))
        return true;
    // Every row of a resumed sparse suffix can cross into the windows after it. The
    // lead must hold the three convolution taps of a checkpoint at its end.
    if (int lead = prefill_lead(start, end - start))
        return wide && !scores && CHUNK > PAIR_ROWS && start >= PAIR_ROWS && end == n &&
               lead >= 8 && end - start - lead <= 3 * WINDOW;
    if (scores || start % WINDOW || end > n)
        return false;
    // The last pass can take everything that is left, including a partial window.
    if (wide && CHUNK > PAIR_ROWS && end == n && end - start < CHUNK)
        return true;
    if (!start && n / WINDOW % 2 != 0)
        return false;
    return (!start && end == PAIR_ROWS) || (wide && CHUNK > PAIR_ROWS && end - start == CHUNK);
}

// If an original checkpoint falls inside a joined block, take the three
// unfiltered taps from the projection while that buffer is still live.
__global__ void save_taps(const BF *proj, float *history, int width, int edge = WINDOW) {
    int channel = blockIdx.x * 256 + threadIdx.x;
    history[blockIdx.y * CONV + channel] = float(proj[(edge - 3 + blockIdx.y) * width + channel]);
}

enum class GdpValues { Rows, Pairs };

inline cudaError_t prefill_recurrence(const GdpInput *input, const float *v,
                                      const GdpCoefficients *coeff, float *state, float *out, int n,
                                      Midpoints<float> mid, cudaStream_t stream,
                                      GdpValues values = GdpValues::Rows, int lead = 0) {
    if (values == GdpValues::Pairs) {
        if (!cold_pass(n))
            return cudaErrorInvalidValue;
        wide_recurrent<<<dim3(2, 24), 128, 0, stream>>>(input, v, coeff, state, out, n, mid[0],
                                                        mid[1], mid[2], window_edge(lead, 0));
        return cudaGetLastError();
    }
    int start = 0;
    auto run = [&](int end) {
        prompt_recurrent<<<dim3(8, 24), 64, 0, stream>>>(input + start * 24, v + start * V,
                                                         coeff + start * 24, state,
                                                         out + start * 1536, end - start);
        start = end;
    };
    for (int i = 0; window_edge(lead, i) < n; ++i) {
        if (!mid[i])
            continue;
        run(window_edge(lead, i));
        if (auto rc = cudaMemcpyAsync(mid[i], state, GDP_SIZE * sizeof(float),
                                      cudaMemcpyDeviceToDevice, stream))
            return rc;
    }
    run(n);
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
    // The first expert projection queues over 100,000 blocks and holds every SM
    // until the last one has started. An urgent stream takes the next free slots
    // instead, so the recurrence runs beside both projections.
    cudaError_t open(bool urgent = false) {
        int least, greatest;
        if (auto rc = cudaDeviceGetStreamPriorityRange(&least, &greatest))
            return rc;
        if (auto rc = cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking,
                                                   urgent ? greatest : 0))
            return rc;
        if (auto rc = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming))
            return rc;
        return cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    }
    cudaError_t enqueue(const GdpInput *input, const float *v, const GdpCoefficients *coeff,
                        float *state, float *out, int n, Midpoints<float> mid,
                        bool cold_pair = false, GdpValues values = GdpValues::Rows,
                        int lead = 0) {
        // Keep the recurrence resident while the expert projections run.
        if (values == GdpValues::Pairs && !cold_pass(n))
            return cudaErrorInvalidValue;
        if (cold_pass(n, cold_pair)) {
            if (values == GdpValues::Pairs)
                return prefill_recurrence(input, v, coeff, state, out, n, mid, stream, values,
                                          lead);
            if (mid[0] || mid[1] || mid[2])
                prompt_recurrent<true><<<dim3(4, 24), 128, 0, stream>>>(
                    input, v, coeff, state, out, n, mid[0], mid[1], mid[2], window_edge(lead, 0));
            else
                prompt_recurrent<<<dim3(4, 24), 128, 0, stream>>>(input, v, coeff, state, out, n);
            return cudaGetLastError();
        }
        return prefill_recurrence(input, v, coeff, state, out, n, mid, stream, values, lead);
    }
    cudaError_t start(const GdpInput *input, const float *v, const GdpCoefficients *coeff,
                      float *state, float *out, int n, Midpoints<float> mid = {},
                      bool cold_pair = false, GdpValues values = GdpValues::Rows, int lead = 0) {
        if (auto rc = cudaEventRecord(ready, cudaStreamPerThread))
            return rc;
        if (auto rc = cudaStreamWaitEvent(stream, ready))
            return rc;
        if (auto rc = enqueue(input, v, coeff, state, out, n, mid, cold_pair, values, lead))
            return rc;
        return cudaEventRecord(done, stream);
    }
    cudaError_t join() { return cudaStreamWaitEvent(cudaStreamPerThread, done); }
};

// Runs the decode expert branch beside the mixer of the preceding layer. A wait
// on an event from a capturing stream brings this stream into the capture, and
// join() brings it back. All calls come from the thread that owns the engine.
struct BranchStream : GdpStream {
    // The stream for the branch's launches: the side stream only inside run().
    cudaStream_t at = cudaStreamPerThread;
    bool pending = false;
    // run() and join() return true on failure and only then write error.
    template <class F> bool run(cudaError_t &error, F &&branch) {
        auto rc = cudaEventRecord(ready, cudaStreamPerThread);
        if (!rc)
            rc = cudaStreamWaitEvent(stream, ready);
        if (!rc) {
            pending = true;
            at = stream;
            branch();
            at = cudaStreamPerThread;
            rc = cudaEventRecord(done, stream);
        }
        if (rc)
            error = rc;
        return rc;
    }
    bool join(cudaError_t &error) {
        pending = false;
        auto rc = GdpStream::join();
        if (rc)
            error = rc;
        return rc;
    }
};
// An early return must not leave the branch unjoined, above all in a capture.
struct BranchJoin {
    BranchStream &side;
    ~BranchJoin() {
        if (side.pending) {
            side.pending = false;
            static_cast<GdpStream &>(side).join();
        }
    }
};

// Each lane owns the same coordinates as norm<D>. Feed the next projection
// from registers after rounding all three updated residuals to BF16.
template <bool Pack = false, bool SaveIndex = false, bool Exact = false>
__global__ void prompt_stream(BF *streams, const BF *write, const BF *keep, const BF *update,
                              const BF *extra, const BF *read, const BF *weight, BF *input, bool mx,
                              const BF *route_read, const BF *route_weight, BF *shortcut,
                              Nvfp4 low = {}, BF *index = nullptr) {
    static_assert((!SaveIndex || Pack || Exact) && !(Pack && Exact));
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
    if constexpr (Pack || Exact) {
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
            auto c = Pack || Exact ? gates[s] : coefficients(s);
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
    __shared__ __align__(16) BF normalized[Pack ? D : 1];
#pragma unroll
    for (int j = 0; j < D / 256; j++) {
        int i = j * 256 + threadIdx.x;
        float result = bf(x[j] * inv * float(weight[i]));
        // DSA uses the BF16 projection input before MXFP8 rounding.
        if constexpr (SaveIndex)
            index[row * D + i] = BF(result);
        BF v;
        if constexpr (Exact) {
            // A warp holds one MXFP8 block of each stripe.
            auto code = mx8::warp_code(result);
            low.values[row * D + i] = code.value;
            if (!(i % 32))
                low.scales[mx8::scale_index(row, i / 32, D)] = code.scale;
            v = BF(code.rounded());
        } else
            v = BF(SaveIndex || mx ? warp_mx(result) : result);
        if constexpr (Pack)
            normalized[i] = v;
        if (!(Pack || Exact) || input)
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
                                   const BF *route_weight, BF *shortcut, uint8_t *low = nullptr,
                                   BF *index = nullptr, bool full = false, bool exact = false) {
    if (exact && low && read) {
        auto out = mx8::layout(low, n, D);
        // Attention projects K and V from the BF16 rows.
        BF *side = next == '*' ? input : nullptr;
        auto kernel = index && next == '*' ? prompt_stream<false, true, true>
                                           : prompt_stream<false, false, true>;
        kernel<<<n, 256>>>(streams, write, keep, update, extra, read, weight, side, true, route_read,
                           route_weight, shortcut, out, index);
        return out;
    }
    if (low && read) {
        auto out = fp4_layout(low, n, D);
        BF *side = full || (next != 'E' && next != '-') ? input : nullptr;
        if (index && next == '*')
            prompt_stream<true, true><<<n, 256>>>(streams, write, keep, update, extra, read, weight,
                                                  side, true, route_read, route_weight, shortcut,
                                                  out, index);
        else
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

// Attention writes BF16 rows. Round them like the output projection's input.
__global__ void prompt_mx(BF *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = BF(warp_mx(float(x[i])));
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

// Each warp multiplies 16 weight rows by two groups of 8 activations.
// Both groups reuse the dequantized weights, with no change in K order.
template <bool Second>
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
    w += size_t(index - r) * (cols / 2) + r * 64;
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
        unpack_group(w + i * 4 + sub * 16, sub, lo);
        unpack_group(w + i * 4 + sub * 16 + 4 * cols, sub, hi);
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

// E4M3 values and UE8M0 scales for the first expert projection. A 128-element
// stripe gives each lane of a quad the eight K values that it owns in each of
// the four MX groups, as in the packed weights.
constexpr int precise_pitch = 768 + 32;
__global__ void quant_precise(const BF *x, uint8_t *out, int rows) {
    int word = blockIdx.x * 128 + threadIdx.x;
    int row = word / 192, i = word % 192;
    // An odd row count ends inside the last block, between two warps.
    if (row >= rows)
        return;
    out += row * precise_pitch;
    float v[4], peak = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = float(x[4 * word + j]);
        peak = fmaxf(peak, fabsf(v[j]));
    }
#pragma unroll
    for (int d = 4; d; d >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    unsigned e = (__float_as_uint(peak / 448.f) + 0x7fffffU) >> 23;
    if (!(i % 8))
        out[768 + i / 8] = e;
    float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
    unsigned bits = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
        bits |= unsigned(__nv_fp8_e4m3(v[j] * inv).__x) << (8 * j);
    int dst = i / 32 * 32 + i % 8 / 2 * 8 + i / 8 % 4 * 2 + i % 2;
    memcpy(__builtin_assume_aligned(out + 4 * dst, 4), &bits, 4);
}

__device__ inline uint4 expert_fragment(const uint8_t *ptr) {
    uint4 p;
    memcpy(&p, __builtin_assume_aligned(ptr, 16), 16);
    return p;
}

// In the cold path each group owns 32 stripes of 128 features. W2 reads
// all 16 assignments and their scales together for each pair of MMAs.
constexpr int expert_stripe = 16 * (64 + 4);
constexpr int expert_panel = 32 * expert_stripe;
static_assert(expert_panel == 16 * expert_pitch(4096));

__device__ __forceinline__ unsigned expert_scales(const uint8_t *p) {
    unsigned bits;
    memcpy(&bits, __builtin_assume_aligned(p, 4), 4);
    return bits;
}

// Two consecutive K=64 products use the low then high pair of UE8M0 scales.
__device__ __forceinline__ void expert_mma(float (&v)[4], uint4 a, uint4 b, uint4 u, unsigned sa,
                                          unsigned sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1."
        "e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(u.x), "r"(u.y), "r"(sa), "r"(sb));
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1."
        "e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {2,0}, {%11}, {2,0};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a.z), "r"(b.z), "r"(a.w), "r"(b.w), "r"(u.z), "r"(u.w), "r"(sa), "r"(sb));
}

// E2M1 codes are exact in E4M3: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the sign. A
// selector with its top bit set replicates the sign of the chosen byte, so
// 0x80 becomes 0xff and its next bit carries the sign of the code. The
// __byte_perm intrinsic would drop that bit.
__device__ __forceinline__ unsigned expert_e4m3_half(unsigned codes) {
    unsigned magnitude = __byte_perm(0x3c383000u, 0x4c484440u, codes & 0x7777);
    unsigned sign;
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sign) : "r"(0x80808080u), "r"(codes));
    return magnitude | ((sign << 1) & 0x80808080u);
}
__device__ __forceinline__ uint2 expert_e4m3(unsigned codes) {
    return {expert_e4m3_half(codes), expert_e4m3_half(codes >> 16)};
}

// One K=32 product covers one MX group on both sides.
template <int Group>
__device__ __forceinline__ void precise_mma(float (&v)[4], uint2 a, uint2 b, uint2 w, unsigned sa,
                                            unsigned sb) {
    asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3."
        "e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,0}, {%11}, {%12,0};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(w.x), "r"(w.y), "r"(sa), "r"(sb),
          "n"(Group));
}

// Each lane has one byte from each of four MMAs. Transpose the 4x4 bytes
// within a quad so that lane j stores the entire word from MMA j.
__device__ __forceinline__ unsigned expert_word(unsigned a, int sub) {
    unsigned b = __shfl_xor_sync(0xffffffff, a, 1);
    unsigned c = __byte_perm(a, b, sub & 1 ? 0x3715 : 0x6240);
    unsigned d = __shfl_xor_sync(0xffffffff, c, 2);
    return __byte_perm(c, d, sub & 2 ? 0x3276 : 0x5410);
}

namespace cold_experts {
// Round both sides of tanh as in expert_output<false>. test_grouped checks
// all BF16 inputs against that implementation on the target GPU.
__device__ __forceinline__ BF activate(float x) {
    float z = fmaxf(bf(x), 0.f) * 0.0625f;
    asm("tanh.approx.f32 %0,%0;" : "+f"(z));
    float a = bf(z * 16.f);
    return BF(a * a);
}

// For a nonnegative BF16 peak, ceil(log2(peak / 6)) changes just
// above the 1.5 significand. Reserve code zero for an all-zero group.
__device__ __forceinline__ unsigned exponent(float peak) {
    unsigned bits = __float_as_uint(peak);
    return max(int(bits != 0), int((bits + 0x3fffffU) >> 23) - 2);
}

// A warp owns 16 assignments (operand A) by 32 features (operand B) for each
// of one or two consecutive panels of an expert, which share every weight
// load. Each quad can quantize one complete MX group without a block
// transpose. Precise takes the activations of quant_precise.
template <bool Precise, int Panels>
__device__ __forceinline__ void expand(int tile, const uint8_t *w, const uint8_t *scales,
                                       const uint8_t *x, const Groups *groups, uint8_t *out) {
    constexpr int cols = 768, rows = 4096;
    int warp = threadIdx.x / 32, r = threadIdx.x % 32 / 4, sub = threadIdx.x % 4;
    int stripe = blockIdx.z * gridDim.x + blockIdx.x;
    int row = groups->tiles[tile].expert * rows + stripe * 128 + warp * 32;
    w += size_t(row) * (cols / 2) + r * 64 + sub * 16;
    scales += row * (cols / 32) + r * 4;
    constexpr int pitch = Precise ? precise_pitch : expert_pitch(cols);
    constexpr int values = Precise ? 32 : 16;
    const uint8_t *lo[Panels], *hi[Panels], *factors[Panels];
#pragma unroll
    for (int p = 0; p < Panels; p++) {
        Group g = groups->tiles[tile + p];
        // Fill short panels from token zero. Only live slots scatter in W2.
        int a = r < g.count ? groups->slots[g.begin + r] : 0;
        int b = r + 8 < g.count ? groups->slots[g.begin + r + 8] : 0;
        lo[p] = x + a / 10 * pitch;
        hi[p] = x + b / 10 * pitch;
        factors[p] = (sub % 2 ? hi[p] : lo[p]) + (Precise ? cols : cols / 2);
        lo[p] += sub * values;
        hi[p] += sub * values;
    }
    float v[Panels][4][4] = {};
#pragma unroll 1
    for (int k = 0; k < cols / 128; k++) {
        uint4 a[Panels][2], b[Panels][2];
        unsigned sa[Panels];
#pragma unroll
        for (int p = 0; p < Panels; p++) {
#pragma unroll
            for (int half = 0; half < (Precise ? 2 : 1); half++) {
                a[p][half] = expert_fragment(lo[p] + k * 4 * values + 16 * half);
                b[p][half] = expert_fragment(hi[p] + k * 4 * values + 16 * half);
            }
            sa[p] = expert_scales(factors[p] + k * 4);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 u = expert_fragment(w + j * 4 * cols + k * 512);
            unsigned sb = expert_scales(scales + j * (cols / 4) + k * 32);
            if constexpr (Precise) {
                uint2 wide[4] = {expert_e4m3(u.x), expert_e4m3(u.y), expert_e4m3(u.z),
                                 expert_e4m3(u.w)};
#pragma unroll
                for (int p = 0; p < Panels; p++) {
                    auto &c = a[p], &d = b[p];
                    precise_mma<0>(v[p][j], {c[0].x, c[0].y}, {d[0].x, d[0].y}, wide[0], sa[p], sb);
                    precise_mma<1>(v[p][j], {c[0].z, c[0].w}, {d[0].z, d[0].w}, wide[1], sa[p], sb);
                    precise_mma<2>(v[p][j], {c[1].x, c[1].y}, {d[1].x, d[1].y}, wide[2], sa[p], sb);
                    precise_mma<3>(v[p][j], {c[1].z, c[1].w}, {d[1].z, d[1].w}, wide[3], sa[p], sb);
                }
            } else {
#pragma unroll
                for (int p = 0; p < Panels; p++)
                    expert_mma(v[p][j], a[p][0], b[p][0], u, sa[p], sb);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < Panels; p++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int assign = r + 8 * h;
            float peak = 0, data[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                data[j] = float(activate(v[p][j / 2][2 * h + j % 2]));
                peak = fmaxf(peak, data[j]);
            }
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, 1));
            unsigned e = exponent(peak);
            float inv = e ? __uint_as_float((254u - e) << 23) : 0.f;
            auto *base = out + (tile + p) * expert_panel + stripe * expert_stripe;
            if (!sub)
                base[1024 + 4 * assign + warp] = e;
            unsigned value = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                auto pair = make_float2(data[2 * j] * inv, data[2 * j + 1] * inv);
                value |= unsigned(__nv_fp4x2_e2m1(pair).__x) << (j * 8);
            }
            value = expert_word(value, sub);
            int dst = assign * 64 + 16 * sub + 4 * warp;
            memcpy(__builtin_assume_aligned(base + dst, 4), &value, 4);
        }
    }
}

// Only even tiles can own a pair. route_tiles::offsets fills every tile
// before the last of an expert and assigns contiguous slot ranges.
__device__ __forceinline__ int panel_run(const Groups *groups, int tile) {
    if (tile >= groups->size)
        return 0;
    int expert = groups->tiles[tile].expert;
    if (tile % 2)
        return groups->tiles[tile - 1].expert != expert;
    return 1 + (tile + 1 < groups->size && groups->tiles[tile + 1].expert == expert);
}

template <bool Precise = false>
__global__ void up(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
                   const uint8_t *__restrict__ x, const Groups *__restrict__ groups,
                   uint8_t *__restrict__ out) {
    int tile = blockIdx.y, run = panel_run(groups, tile);
    if (run == 2)
        expand<Precise, 2>(tile, w, scales, x, groups, out);
    else if (run)
        expand<Precise, 1>(tile, w, scales, x, groups, out);
}

// Share each W2 weight fragment across one or two consecutive panels.
// Each assignment keeps its own accumulator and the original K order.
template <int Panels>
__device__ __forceinline__ void project(Group g, int count, const uint8_t *w, const uint8_t *scales,
                                        const uint8_t *x, const Groups *groups, BF *out) {
    constexpr int cols = 4096, rows = 768;
    int warp = threadIdx.x / 32, r = threadIdx.x % 32 / 4, sub = threadIdx.x % 4;
    int first = blockIdx.x * 128 + warp * 32;
    int row = g.expert * rows + first;
    w += size_t(row) * (cols / 2) + r * 64 + sub * 16;
    scales += row * (cols / 32) + r * 4;
    x += blockIdx.y * expert_panel;
    float v[Panels][4][4] = {};
#pragma unroll 1
    for (int k = 0; k < cols / 128; k++) {
        uint4 a[Panels], b[Panels];
        unsigned sa[Panels];
#pragma unroll
        for (int p = 0; p < Panels; p++) {
            const auto *stripe = x + p * expert_panel + k * expert_stripe;
            a[p] = expert_fragment(stripe + r * 64 + sub * 16);
            b[p] = expert_fragment(stripe + (r + 8) * 64 + sub * 16);
            sa[p] = expert_scales(stripe + 1024 + (r + 8 * (sub % 2)) * 4);
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint4 u = expert_fragment(w + j * 4 * cols + k * 512);
            unsigned sb = expert_scales(scales + j * (cols / 4) + k * 32);
#pragma unroll
            for (int p = 0; p < Panels; p++)
                expert_mma(v[p][j], a[p], b[p], u, sa[p], sb);
        }
    }
#pragma unroll
    for (int p = 0; p < Panels; p++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            int assign = 16 * p + r + 8 * h;
            if (assign >= count)
                continue;
            int index = groups->slots[g.begin + assign] * rows + first + 2 * sub;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                BF pair[2] = {BF(v[p][j][2 * h]), BF(v[p][j][2 * h + 1])};
                memcpy(__builtin_assume_aligned(out + index + 8 * j, 4), pair, 4);
            }
        }
    }
}

__global__ void down(const uint8_t *__restrict__ w, const uint8_t *__restrict__ scales,
                     const uint8_t *__restrict__ x, const Groups *__restrict__ groups,
                     BF *__restrict__ out) {
    int tile = blockIdx.y, run = panel_run(groups, tile);
    if (!run)
        return;
    Group g = groups->tiles[tile];
    if (run == 2)
        project<2>(g, 16 + groups->tiles[tile + 1].count, w, scales, x, groups, out);
    else
        project<1>(g, g.count, w, scales, x, groups, out);
}
} // namespace cold_experts

template <bool Second, bool Fixed = false, int width = 16, bool Linear = false, bool Vector = false,
          bool Panel = false>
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
    constexpr int span = Panel && !Second ? 128 : 64;
    static_assert(!Panel || (Fixed && Linear && width == 16 && (Vector || !Second)));
    int row = tile * span + (threadIdx.x / 32) * 16 + r;
    int index = g.expert * rows + row;
    static_assert(width == 16 || width == 32);
    const uint8_t *inputs[width / 8];
#pragma unroll
    for (int j = 0; j < width / 8; j++) {
        // W1 can store the packed intermediate in expert order. W2 then
        // streams consecutive rows; only its final output needs scattering.
        int offset = g.begin + r + 8 * j;
        int slot = r + 8 * j < g.count ? (Second && Linear ? offset : groups->slots[offset]) : 0;
        if constexpr (Panel && Second)
            inputs[j] = x + blockIdx.y * expert_panel;
        else
            inputs[j] = x + (Second ? slot : slot / 10) * expert_pitch(cols);
    }
    w += size_t(index - r) * (cols / 2) + r * 64;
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
        auto a = expert_fragment(w + q), b = expert_fragment(w + q + 4 * cols);
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
            uint4 u;
            unsigned sb;
            const uint8_t *in = inputs[j];
            if constexpr (Panel && Second) {
                int assignment = r + 8 * j;
                in += (i / 128) * expert_stripe;
                u = expert_fragment(in + assignment * 64 + sub * 16);
                memcpy(&sb, __builtin_assume_aligned(in + 1024 + assignment * 4, 4), 4);
            } else {
                u = expert_fragment(in + i / 2 + sub * 16);
                if constexpr (Fixed)
                    memcpy(&sb, __builtin_assume_aligned(in + cols / 2 + i / 32, 4), 4);
                else
                    memcpy(&sb, in + cols / 2 + i / 32, 4);
            }
            expert_mma(v[j], a, b, u, sa, sb);
        }
    }
    if constexpr (!Second || Vector) {
        // Transpose the fragments in shared memory for either W1 packing
        // or contiguous 16-byte writes to the original W2 routing slots.
        __shared__ __align__(16) BF temp[width][span + 8];
#pragma unroll
        for (int j = 0; j < width / 8; j++) {
#pragma unroll
            for (int k = 0; k < 2; k++) {
                int assignment = 8 * j + 2 * sub + k;
                temp[assignment][row % span] = expert_output<Second>(v[j][k]);
                temp[assignment][row % span + 8] = expert_output<Second>(v[j][k + 2]);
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
            for (int assign = threadIdx.x / (span / 8); assign < width; assign += 16) {
                // Fill the last panel completely. The W2 scatter above
                // writes only the assignments that actually exist.
                if (!Panel && assign >= g.count)
                    return;
                int l = threadIdx.x % (span / 8);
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
                if constexpr (Panel) {
                    auto *base = out + blockIdx.y * expert_panel + tile * expert_stripe;
                    if (!(l % 4))
                        base[1024 + assign * 4 + l / 4] = e;
                    int dst = assign * 64 + (l % 4) * 16 + (l / 4) * 4;
                    memcpy(__builtin_assume_aligned(base + dst, 4), &bits, 4);
                } else {
                    int slot = Linear ? g.begin + assign : groups->slots[g.begin + assign];
                    uint8_t *base = out + slot * expert_pitch(rows);
                    if (!(l % 4))
                        base[rows / 2 + tile * 2 + l / 4] = e;
                    int dst = tile / 2 * 64 + (l % 4) * 16 + (tile % 2) * 8 + (l / 4) * 4;
                    memcpy(__builtin_assume_aligned(base + dst, 4), &bits, 4);
                }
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

inline void panels(int n, const uint8_t *w1, const uint8_t *s1, const uint8_t *w2,
                   const uint8_t *s2, const uint8_t *x, const Groups *groups, uint8_t *mid, BF *y,
                   bool precise = false) {
    int tiles = group_limit(n);
    auto *up = precise ? cold_experts::up<true> : cold_experts::up<false>;
    // Visit adjacent groups for each W1 stripe. W2 shares weights across
    // adjacent panels of the same expert within each of six output stripes.
    up<<<dim3(1, tiles, 32), 128>>>(w1, s1, x, groups, mid);
    cold_experts::down<<<dim3(6, tiles), 128>>>(w2, s2, mid, groups, y);
}

inline void project(int v, int n, const uint8_t *w1, const uint8_t *s1, const uint8_t *w2,
                    const uint8_t *s2, const uint8_t *x, const Groups *groups, uint8_t *mid,
                    BF *y) {
    int a = grid[v], tiles = group_limit(n, width(v));
    dim3 up(a, tiles, 64 / a), down(12, tiles);
    auto pair = [&](auto fixed, auto count, auto ordered, auto packed) {
        grouped_fp4<false, decltype(fixed)::value, decltype(count)::value, decltype(ordered)::value>
            <<<up, 128>>>(w1, s1, x, groups, mid, 4096, 768);
        grouped_fp4<true, decltype(fixed)::value, decltype(count)::value, decltype(ordered)::value,
                    decltype(packed)::value><<<down, 128>>>(w2, s2, mid, groups, y, 768, 4096);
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
} // namespace prefill_trial

template <int N> struct alignas(16) Rows {
    static constexpr bool wide = N > PAIR_ROWS;
    // Prefill uses Prompt's BF16 input, shortcut and update. The FP32 update
    // and gate addresses still identify the destination in forward's project lambda.
    static constexpr int decode_rows = wide ? 1 : N;
    // Residuals have already been rounded to BF16 by write_stream.
    std::conditional_t<N == CHUNK, BF, float> streams[N * 3 * D];
    float x[decode_rows * D], update[decode_rows * D], shortcut[decode_rows * D], extra[N * D];
    // GDP consumes K directly from Prompt::result. Only attention writes k;
    // ff holds the two MTP inputs, not the prefill FFN projection.
    float q[N * 4096], k[N * (wide ? 256 : K)], v[N * V], gate[decode_rows * 1536];
    float dt[N * 24], beta[N * 72], mixed[N * 4096];
    float ff[N * (wide ? 2 * D : 12288)], router[N * 512], latent[N * 768];
    // Only packed W1 is permitted above PAIR_ROWS. A BF16 pair buffer
    // accommodates all four windows of packed activations and their scales.
    std::conditional_t<N == CHUNK, BF, float> intermediate[std::min(N, PAIR_ROWS) * 10 * 4096];
    // Both block paths store W2 in Prompt::result. Only decoding needs a bank.
    std::conditional_t<N == CHUNK, std::nullptr_t, float[N * 10 * 768]> bank;
    Route route[N];
};
static_assert(sizeof(Rows<CHUNK>::intermediate) >= CHUNK * 10 * expert_pitch(4096));
static_assert(sizeof(Rows<CHUNK>::intermediate) >= group_limit(CHUNK) * expert_panel);
constexpr int ATTN_TILE = 64;
struct Prompt {
    uint32_t ids[CONTEXT];
    Rows<CHUNK> rows;
    alignas(256) BF input[CHUNK * 12288], result[CHUNK * 12288];
    BF update[CHUNK * D], shortcut[CHUNK * D];
    Groups groups;
    GdpCoefficients coeff[CHUNK * 24];
#if defined(NANO_LONG_CONTEXT) || defined(NANO_PAGED_CONTEXT)
    GdpInput gdp[CHUNK * 24];
    float scores[ATTN_TILE * 16 * WINDOW];
    BF probabilities[ATTN_TILE * 16 * WINDOW];
#else
    // Move the padding before low to the start of GDP's Q/K vectors.
    // Keep the original cuBLAS alignment: changing it can change dense scores.
    alignas(8) float scores[ATTN_TILE * 16 * WINDOW];
    BF probabilities[ATTN_TILE * 16 * WINDOW];
    alignas(256) GdpInput gdp[CHUNK * 24];
#endif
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

// FP4 values are row-major but the scales must start at a tile boundary
// for each independent cuBLASLt call. Copy four scales without requantizing.
__global__ void segment_scales(const uint8_t *src, uint8_t *dst, int start, int n, int k) {
    int row = blockIdx.y * 128 + threadIdx.x;
    int col = blockIdx.x * 4;
    if (row < n)
        memcpy(dst + fp4_scale_index(row, col, k), src + fp4_scale_index(start + row, col, k), 4);
}

// Cold prompts share packing and expert projections. Every operation with
// a causal dependency starts again at row zero in its own session.
struct Gemm;
struct ShortBatch {
    int count = 0;
    Lane lanes[SLOTS];
    int lengths[SLOTS];

    void push(Lane lane, int length) {
        lanes[count] = lane;
        lengths[count++] = length;
    }

    template <class F> void each(F f) const {
        int start = 0;
        for (int i = 0; i < count; ++i) {
            f(lanes[i], start, lengths[i]);
            start += lengths[i];
        }
    }

    void convolve(Prompt *p, const BF *weight, const BF *a, const BF *bias, int layer,
                  int slot, int offset, int cols) const {
        each([&](Lane l, int start, int n) {
            auto *h = l.history + layer * TAPS + offset;
            auto *proj = p->result + start * cols;
            auto *coeff = p->coeff + start * 24;
            auto *gdp = p->gdp + start * 24;
            if (slot == 4)
                gdp_conv<true><<<3 * n, 256>>>(proj, h, weight, n, p->rows.dt + start * 24, a,
                                               bias, coeff, gdp);
            else if (slot == 5)
                gdp_conv<false><<<9 * n, 256>>>(proj, h, weight, n, p->rows.beta + start * 72,
                                                nullptr, nullptr, coeff, gdp);
            else
                prompt_conv<<<dim3(cols / 256, n), 256>>>(proj, p->rows.v + start * cols, h,
                                                           weight, n, cols);
        });
    }

    cudaError_t recur(Prompt *p, int layer) const {
        each([&](Lane l, int start, int n) {
            prompt_recurrent<<<dim3(8, 24), 64>>>(
                p->gdp + start * 24, p->rows.v + start * V, p->coeff + start * 24,
                l.state + layer * GDP_SIZE, p->rows.mixed + start * 1536, n);
        });
        return cudaGetLastError();
    }

    void store_kv(const float *k, const float *v, int layer) const {
        each([&](Lane l, int start, int n) {
            cache_rows<<<dim3(4, n), 128>>>(k + start * 256, v + start * 256,
                                             l.kv + kv_offset(layer, l.capacity), 0, nullptr);
        });
    }
    void store_keys(const BF *projected, int layer) const;
    void attend(Gemm &g, const BF *q, BF *mixed, int layer) const;
};

// Row-major activations and weights are already column-major transposes.
// Reuse a single packed input for all projections of the same normalized row.
struct Gemm {
    cublasHandle_t handle;
    Prompt *p;
    int n;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    cublasLtHandle_t lt = nullptr;
    Nvfp4 low_input;
    Nvfp4 exact_input; // the current BF16 input as native MXFP8, once packed
    bool cold_pair = false;
    const ShortBatch *group = nullptr;
    int lead = 0; // rows before the first window boundary, a GEMM of their own

    // A different query count can change cuBLAS's K reduction. For partial
    // tiles select a workspace-free algorithm at the full tile size, then
    // execute it on just the requested rows.
    cublasStatus_t multiply(cublasOperation_t op, int m, int count, int k, float alpha,
                            const BF *left, int stride, const BF *right, void *out,
                            cudaDataType_t type, int tile) {
        float zero = 0;
        // Full passes already have stable reductions except for the four
        // DSA weights. Scoring uses a separate, uncached vocabulary GEMM.
        if (!lt || (count >= tile && m != 4))
            return cublasGemmEx(handle, op, CUBLAS_OP_N, m, count, k, &alpha, left, CUDA_R_16BF,
                                stride, right, CUDA_R_16BF, k, &zero, out, type, m,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);

        cublasLtMatmulDescOpaque_t desc;
        cublasLtMatrixLayoutOpaque_t a, b, c;
        cublasLtMatmulPreferenceOpaque_t pref;
        auto rc = cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        if (!rc)
            rc = cublasLtMatmulDescSetAttribute(&desc, CUBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op));
        if (!rc)
            rc = cublasLtMatrixLayoutInit(&a, CUDA_R_16BF, op == CUBLAS_OP_T ? k : m,
                                           op == CUBLAS_OP_T ? m : k, stride);
        if (!rc)
            rc = cublasLtMatrixLayoutInit(&b, CUDA_R_16BF, k, tile, k);
        if (!rc)
            rc = cublasLtMatrixLayoutInit(&c, type, m, tile, m);
        if (!rc)
            rc = cublasLtMatmulPreferenceInit(&pref);
        // The default assumes 256-byte alignment, but the attention score
        // and probability buffers are only eight-byte aligned.
        auto align = [&](cublasLtMatmulPreferenceAttributes_t attr, const void *ptr) {
            uint32_t bytes = 256;
            while (uintptr_t(ptr) % bytes)
                bytes /= 2;
            if (!rc && bytes < 256)
                rc = cublasLtMatmulPreferenceSetAttribute(&pref, attr, &bytes, sizeof(bytes));
        };
        align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, left);
        align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, right);
        align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, out);
        align(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, out);
        cublasLtMatmulHeuristicResult_t plan;
        int found = 0;
        if (!rc)
            rc = cublasLtMatmulAlgoGetHeuristic(lt, &desc, &a, &b, &c, &c, &pref, 1, &plan, &found);
        uint64_t cols = count;
        for (auto *layout : {&b, &c})
            if (!rc)
                rc = cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_COLS,
                                                       &cols, sizeof(cols));
        if (rc)
            return rc;
        if (!found)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        return cublasLtMatmul(lt, &desc, &alpha, left, &a, right, &b, &zero, out, &c, out, &c,
                              &plan.algo, nullptr, 0, cudaStreamPerThread);
    }

    void quantize(int k) { low_input = pack_fp4<4>(p->input, p->low, n, k); }
    // Same operands as the BF16 product of MXFP8-rounded rows.
    void exact_project(Nvfp4 w, float *out, int rows, int k, BF *dst) {
        if (status != CUBLAS_STATUS_SUCCESS)
            return;
        if (!exact_input.values)
            exact_input = mx8::launch(p->input, p->low, n, k);
        status = mx8::gemm(lt, w, exact_input, dst, rows, n, k);
        if (out && status == CUBLAS_STATUS_SUCCESS)
            cast_rows<<<rows * n / 256, 256>>>(dst, out, rows * n);
    }
    void low_project(Nvfp4 w, float *out, int rows, int k, BF *dst) {
        if (group) {
            // Changing N can change the split-K reduction even for the same
            // packed input. Preserve the individual prompt shapes. Reuse the
            // unused tail of low on the same stream for unaligned scale tiles.
            constexpr size_t offset = fp4_bytes(WINDOW, 12288);
            static_assert(offset + WINDOW * 12288 / 16 <= sizeof(Prompt::low));
            group->each([&](Lane, int start, int count) {
                if (status != CUBLAS_STATUS_SUCCESS)
                    return;
                Nvfp4 x{low_input.values + start * (k / 2), low_input.scales + start * (k / 16)};
                if (start % 128) {
                    x.scales = p->low + offset;
                    segment_scales<<<dim3(k / 64, (count + 127) / 128), 128>>>(
                        low_input.scales, x.scales, start, count, k);
                }
                status = fp4_gemm(lt, p->workspace, w, x, dst + start * rows, rows, count, k);
            });
        } else if (status == CUBLAS_STATUS_SUCCESS)
            status = fp4_gemm(lt, p->workspace, w, low_input, dst, rows, n, k, !lead);
        if (out && status == CUBLAS_STATUS_SUCCESS)
            cast_rows<<<rows * n / 256, 256>>>(p->result, out, rows * n);
    }
    // Keep only a band of queries live. K and V are already rounded to E4M3;
    // round probabilities to BF16 only after the stable FP32 softmax.
    template <class T> void attend(const BF *q, const T *kv, BF *mixed, int prefix = 0) {
        auto *cache = p->result + CHUNK * 4096;
        const int length = prefix + n;
        cast_rows<<<length * 2, 256>>>(kv, cache, length * 512);
        // A shorter final K dimension can change cuBLAS's reduction order
        // even for earlier queries. Mask and zero-pad the last key tile.
        int padding = (ATTN_TILE - length % ATTN_TILE) % ATTN_TILE;
        if (padding && cudaMemsetAsync(cache + length * 512, 0, padding * 512 * sizeof(BF),
                                       cudaStreamPerThread)) {
            status = CUBLAS_STATUS_EXECUTION_FAILED;
            return;
        }
        // Queries and output are suffix-local. Preserve the cold pass's
        // absolute tile ends, key widths and causal mask.
        for (int t = 0; t < n && status == CUBLAS_STATUS_SUCCESS;) {
            int first = prefix + t;
            int rows = std::min(n - t, ATTN_TILE - first % ATTN_TILE);
            int width = (first / ATTN_TILE + 1) * ATTN_TILE, count = rows * 16;
            status = multiply(CUBLAS_OP_T, width, count, 256, 0.0625f, cache, 512, q + t * 4096,
                              p->scores, CUDA_R_32F, ATTN_TILE * 16);
            if (status != CUBLAS_STATUS_SUCCESS)
                return;
            causal_softmax<<<count, 256>>>(p->scores, p->probabilities, first, width);
            status = multiply(CUBLAS_OP_N, 256, count, width, 1, cache + 256, 512,
                              p->probabilities, mixed + t * 4096, CUDA_R_16BF, ATTN_TILE * 16);
            t += rows;
        }
    }
    void input(const float *x, int k) {
        cast_rows<<<(k * n + 255) / 256, 256>>>(x, p->input, n * k);
    }
    void project(const BF *w, float *out, int rows, int k, bool full = false, BF *dst = nullptr,
                 const BF *src = nullptr, bool windows = false) {
        if (status != CUBLAS_STATUS_SUCCESS)
            return;
        // Keep the original cuBLAS reductions for DSA weights, GDP decay
        // and the 128-column index keys (which change at 8192 rows).
        // The large matrices of the FP4 path use one window at a time, so a
        // joined pass gives the same rows as separate windows.
        int step = rows <= 24 || windows ? WINDOW : rows == 128 ? PAIR_ROWS : n;
        // Keep the serial cuBLAS shape for BF16 as well: even one changed
        // router score can change the next layer.
        for (int i = 0, part = 0, count; i < n && status == CUBLAS_STATUS_SUCCESS; i += count) {
            if (group)
                step = group->lengths[part++];
            count = std::min(n - i, i || !lead ? step : lead);
            // A partial window at the end of a joined pass keeps its own shape,
            // and so do the full windows before it.
            if (!group && count > WINDOW)
                count -= count % WINDOW;
            void *result = full ? static_cast<void *>(out + i * rows)
                                : static_cast<void *>((dst ? dst : p->result) + i * rows);
            // Rows after a lead can lose the alignment that selects the cuBLAS kernel.
            void *target = result;
            const size_t bytes = size_t(count) * rows * (full ? sizeof(float) : sizeof(BF));
            if (lead && i && uintptr_t(result) % 256)
                target = p->result + CHUNK * 128;
            status = multiply(CUBLAS_OP_T, rows, count, k, 1, w, k,
                              (src ? src : p->input) + i * k, target,
                              full ? CUDA_R_32F : CUDA_R_16BF, WINDOW);
            if (target != result && status == CUBLAS_STATUS_SUCCESS &&
                cudaMemcpyAsync(result, target, bytes, cudaMemcpyDeviceToDevice,
                                cudaStreamPerThread))
                status = CUBLAS_STATUS_EXECUTION_FAILED;
        }
        if (!full && out && status == CUBLAS_STATUS_SUCCESS)
            cast_rows<<<(rows * n + 255) / 256, 256>>>(p->result, out, n * rows);
    }
};

inline void ShortBatch::attend(Gemm &g, const BF *q, BF *mixed, int layer) const {
    each([&](Lane l, int start, int n) {
        if (g.status == CUBLAS_STATUS_SUCCESS) {
            Gemm part{g.handle, g.p, n};
            part.lt = g.lt;
            part.attend(q + start * 4096, l.kv + kv_offset(layer, l.capacity), mixed + start * 4096);
            g.status = part.status;
        }
    });
}
