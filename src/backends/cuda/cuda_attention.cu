// Scaled-dot-product attention for q, k, v, out laid out as [batch * heads, seq, head_dim], with an
// optional causal mask and an optional additive one. Two implementations; forward reports which one it used
// and backward follows:
//
// GEMM path (seq <= 2048 by default, any head dim; also every masked or rectangular call): the [queries, keys]
// score matrices are materialized a chunk of heads at a time and every product runs as a cuBLAS strided-batched GEMM. At these
// lengths the score matrices are small and cuBLAS runs near peak, several times faster than the
// tiled kernels. Forward: S = scale * Q K^T, P = softmax(S) in place (saving the log-sum-exp),
// O = P V. Backward: S and dP = dO V^T are recomputed, turned into P and dS = P * (dP - delta) * scale
// in place, then dV = P^T dO, dK = dS^T Q, dQ = dS K. cuBLAS and the row kernels reduce in a
// fixed order, so this path is deterministic too. Under fp16/bf16 autocast the GEMM operands
// (Q, K, V, dO, P, dS) are rounded to half precision for tensor cores; scores, the softmax, lse
// and every GEMM output stay fp32.
//
// Tiled path (longer sequences, head dims up to 128; other sizes run zero-padded to 16/32/64/128),
// whose memory stays linear in seq. Head dims above 128 take the GEMM path at every length:
//
// Forward: each query row is owned by a group of head_dim / 16 threads holding 16-element slices
// in registers; K/V stream through shared memory in tiles while an online softmax accumulates the
// output. The row's log-sum-exp is saved for backward.
//
// Backward (FlashAttention-2 split): delta_i = dO_i . O_i, then one kernel where thread groups own
// key rows and accumulate dK/dV over all queries, and one where they own query rows and accumulate
// dQ over all keys. Every output element is written by exactly one thread, so there are no atomics
// and results are deterministic.
//
// Keeping each row's state in registers split across a thread group (instead of one thread per row
// with rows in shared memory) keeps shared memory to the tiles all threads read together, which
// lets many more warps run per multiprocessor.

#include "cuda_ops.cuh"
#include "cuda_common.h"
#include "cuda_reduce.cuh"
#include "cuda_dtype.cuh"
#include "allocator.h"

#include <mma.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>

#ifdef USE_CUDA

namespace cuda {

namespace {

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    explicit DeviceBuffer(size_t n) : bytes(std::max<size_t>(n, 4)) { ptr = get_memory(Device::CUDA, bytes); }
    ~DeviceBuffer() { free_memory(Device::CUDA, ptr, bytes); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    float* f() const { return static_cast<float*>(ptr); }
};

// Each row (query or key) is owned by a group of SPLIT = D / 16 adjacent threads; thread `part`
// of the group holds elements [part * 16, part * 16 + 16) of the row in registers. Dot products
// are partial sums over the slice combined across the group with shuffles. Loops run over
// warp-uniform bounds so every lane reaches every shuffle; masks are applied after the shuffle.
constexpr int kSlice = 16;
constexpr int kRows = 64;   // rows per block (blockDim = kRows * SPLIT)
constexpr int kTile = 32;   // rows per shared-memory tile

template <int SPLIT>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
    for (int offset = SPLIT / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// Loads rows [row0, row0 + kTile) of a [S, D] head into shared memory (row-major), zero-padded.
template <int D>
__device__ void load_tile(float* dst, const float* head, int row0, int S) {
    for (int idx = threadIdx.x; idx < kTile * D; idx += blockDim.x) {
        int row = row0 + idx / D;
        dst[idx] = (row < S) ? head[(int64_t)row0 * D + idx] : 0.0f;
    }
}

// Copies this thread's 16-element slice of a row from global memory (zeros past the end).
__device__ __forceinline__ void load_slice(float (&dst)[kSlice], const float* row, bool valid) {
#pragma unroll
    for (int e = 0; e < kSlice; ++e) dst[e] = valid ? row[e] : 0.0f;
}

// Dot product of a register slice with a 16-float slice of shared memory (16-byte aligned).
__device__ __forceinline__ float slice_dot(const float (&a)[kSlice], const float* smem_slice) {
    const float4* b = reinterpret_cast<const float4*>(smem_slice);
    float s = 0.0f;
#pragma unroll
    for (int e4 = 0; e4 < kSlice / 4; ++e4) {
        float4 v = b[e4];
        s += a[e4 * 4] * v.x + a[e4 * 4 + 1] * v.y + a[e4 * 4 + 2] * v.z + a[e4 * 4 + 3] * v.w;
    }
    return s;
}

// acc = acc * scale_acc + w * smem_slice
__device__ __forceinline__ void slice_axpby(float (&acc)[kSlice], float scale_acc, float w, const float* smem_slice) {
    const float4* b = reinterpret_cast<const float4*>(smem_slice);
#pragma unroll
    for (int e4 = 0; e4 < kSlice / 4; ++e4) {
        float4 v = b[e4];
        acc[e4 * 4] = acc[e4 * 4] * scale_acc + w * v.x;
        acc[e4 * 4 + 1] = acc[e4 * 4 + 1] * scale_acc + w * v.y;
        acc[e4 * 4 + 2] = acc[e4 * 4 + 2] * scale_acc + w * v.z;
        acc[e4 * 4 + 3] = acc[e4 * 4 + 3] * scale_acc + w * v.w;
    }
}

// grid (ceil(S / kRows), batch * heads); the thread group `row` owns query blockIdx.x * kRows + row
template <int D>
__global__ void k_attention_forward(const float* q, const float* k, const float* v, float* out, float* lse,
                                    int S, bool causal, float scale) {
    constexpr int SPLIT = D / kSlice;
    extern __shared__ __align__(16) float smem[];
    float* Ks = smem;            // [kTile][D]
    float* Vs = Ks + kTile * D;  // [kTile][D]

    int64_t head = (int64_t)blockIdx.y * S * D;
    int row = threadIdx.x / SPLIT, part = threadIdx.x % SPLIT;
    int block_row0 = blockIdx.x * kRows;
    int i = block_row0 + row;
    bool active = i < S;
    int off = part * kSlice;

    float qv[kSlice], acc[kSlice];
    load_slice(qv, q + head + (int64_t)i * D + off, active);
#pragma unroll
    for (int e = 0; e < kSlice; ++e) acc[e] = 0.0f;
    float m = -INFINITY, l = 0.0f;

    int key_end = causal ? min(S, block_row0 + kRows) : S;
    for (int j0 = 0; j0 < key_end; j0 += kTile) {
        __syncthreads();
        load_tile<D>(Ks, k + head, j0, S);
        load_tile<D>(Vs, v + head, j0, S);
        __syncthreads();
        int jn = min(kTile, S - j0);
        for (int jj = 0; jj < jn; ++jj) {
            float s = group_sum<SPLIT>(slice_dot(qv, Ks + jj * D + off)) * scale;
            if (causal && j0 + jj > i) continue;  // after the shuffle: masked keys contribute nothing
            float m_new = fmaxf(m, s);
            float correction = expf(m - m_new);
            float p = expf(s - m_new);
            l = l * correction + p;
            slice_axpby(acc, correction, p, Vs + jj * D + off);
            m = m_new;
        }
    }

    if (active) {
        float inv = 1.0f / l;
        float* o = out + head + (int64_t)i * D + off;
#pragma unroll
        for (int e = 0; e < kSlice; ++e) o[e] = acc[e] * inv;
        if (part == 0) lse[(int64_t)blockIdx.y * S + i] = m + logf(l);
    }
}

// Element strides of batch, head and position of a [batch, heads, time, D] operand (D contiguous)
struct Layout {
    int64_t batch, head, row;
};
// The given strides, or those of contiguous [batch, heads, time, D] when all are zero
Layout layout_of(const int64_t strides[3], int heads, int time, int D) {
    if (strides[0] == 0 && strides[1] == 0 && strides[2] == 0) return {(int64_t)heads * time * D, (int64_t)time * D, (int64_t)D};
    return {strides[0], strides[1], strides[2]};
}

// delta_i = dO_i . O_i, one warp per row; row = (b * heads + h) * Sq + i
template <typename T>
__global__ void k_attention_delta(const T* out, const T* dout, float* delta, int64_t rows, int D, int heads, int Sq,
                                  Layout lo, Layout ld) {
    int64_t row = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= rows) return;  // whole warps exit together
    int64_t bh = row / Sq, i = row - bh * Sq, b = bh / heads, h = bh - b * heads;
    const T* o = out + b * lo.batch + h * lo.head + i * lo.row;
    const T* g = dout + b * ld.batch + h * ld.head + i * ld.row;
    float s = 0.0f;
    for (int d = lane; d < D; d += 32) s += to_float(o[d]) * to_float(g[d]);
    for (int offset = 16; offset > 0; offset /= 2) s += __shfl_down_sync(0xffffffff, s, offset);
    if (lane == 0) delta[row] = s;
}

// grid (ceil(S / kRows), batch * heads); the thread group `row` owns key blockIdx.x * kRows + row
template <int D>
__global__ void k_attention_backward_kv(const float* q, const float* k, const float* v, const float* dout,
                                        const float* lse, const float* delta, float* dk, float* dv,
                                        int S, bool causal, float scale) {
    constexpr int SPLIT = D / kSlice;
    extern __shared__ __align__(16) float smem[];
    float* Qs = smem;            // [kTile][D]
    float* Gs = Qs + kTile * D;  // [kTile][D]  (dO)
    float* Ls = Gs + kTile * D;  // [kTile]     (lse)
    float* Ds = Ls + kTile;      // [kTile]     (delta)

    int64_t head = (int64_t)blockIdx.y * S * D;
    int64_t row_base = (int64_t)blockIdx.y * S;
    int row = threadIdx.x / SPLIT, part = threadIdx.x % SPLIT;
    int block_row0 = blockIdx.x * kRows;
    int j = block_row0 + row;
    bool active = j < S;
    int off = part * kSlice;

    float kv[kSlice], vv[kSlice], gk[kSlice], gv[kSlice];
    load_slice(kv, k + head + (int64_t)j * D + off, active);
    load_slice(vv, v + head + (int64_t)j * D + off, active);
#pragma unroll
    for (int e = 0; e < kSlice; ++e) gk[e] = gv[e] = 0.0f;

    int query_start = causal ? (block_row0 / kTile) * kTile : 0;  // queries i >= j only
    for (int i0 = query_start; i0 < S; i0 += kTile) {
        __syncthreads();
        load_tile<D>(Qs, q + head, i0, S);
        load_tile<D>(Gs, dout + head, i0, S);
        for (int r = threadIdx.x; r < kTile; r += blockDim.x) {
            int i = i0 + r;
            Ls[r] = (i < S) ? lse[row_base + i] : 0.0f;
            Ds[r] = (i < S) ? delta[row_base + i] : 0.0f;
        }
        __syncthreads();
        int in = min(kTile, S - i0);
        for (int ii = 0; ii < in; ++ii) {
            float s = group_sum<SPLIT>(slice_dot(kv, Qs + ii * D + off));
            float dp = group_sum<SPLIT>(slice_dot(vv, Gs + ii * D + off));
            if (causal && i0 + ii < j) continue;
            float p = expf(s * scale - Ls[ii]);
            float ds = p * (dp - Ds[ii]) * scale;
            slice_axpby(gv, 1.0f, p, Gs + ii * D + off);
            slice_axpby(gk, 1.0f, ds, Qs + ii * D + off);
        }
    }

    if (active) {
        float* dkr = dk + head + (int64_t)j * D + off;
        float* dvr = dv + head + (int64_t)j * D + off;
#pragma unroll
        for (int e = 0; e < kSlice; ++e) {
            dkr[e] = gk[e];
            dvr[e] = gv[e];
        }
    }
}

// grid (ceil(S / kRows), batch * heads); the thread group `row` owns query blockIdx.x * kRows + row
template <int D>
__global__ void k_attention_backward_q(const float* q, const float* k, const float* v, const float* dout,
                                       const float* lse, const float* delta, float* dq,
                                       int S, bool causal, float scale) {
    constexpr int SPLIT = D / kSlice;
    extern __shared__ __align__(16) float smem[];
    float* Ks = smem;            // [kTile][D]
    float* Vs = Ks + kTile * D;  // [kTile][D]

    int64_t head = (int64_t)blockIdx.y * S * D;
    int row = threadIdx.x / SPLIT, part = threadIdx.x % SPLIT;
    int block_row0 = blockIdx.x * kRows;
    int i = block_row0 + row;
    bool active = i < S;
    int off = part * kSlice;

    float qv[kSlice], gov[kSlice], gq[kSlice];
    load_slice(qv, q + head + (int64_t)i * D + off, active);
    load_slice(gov, dout + head + (int64_t)i * D + off, active);
#pragma unroll
    for (int e = 0; e < kSlice; ++e) gq[e] = 0.0f;
    float li = active ? lse[(int64_t)blockIdx.y * S + i] : 0.0f;
    float di = active ? delta[(int64_t)blockIdx.y * S + i] : 0.0f;

    int key_end = causal ? min(S, block_row0 + kRows) : S;
    for (int j0 = 0; j0 < key_end; j0 += kTile) {
        __syncthreads();
        load_tile<D>(Ks, k + head, j0, S);
        load_tile<D>(Vs, v + head, j0, S);
        __syncthreads();
        int jn = min(kTile, S - j0);
        for (int jj = 0; jj < jn; ++jj) {
            float s = group_sum<SPLIT>(slice_dot(qv, Ks + jj * D + off));
            float dp = group_sum<SPLIT>(slice_dot(gov, Vs + jj * D + off));
            if (causal && j0 + jj > i) continue;
            float p = expf(s * scale - li);
            float ds = p * (dp - di) * scale;
            slice_axpby(gq, 1.0f, ds, Ks + jj * D + off);
        }
    }

    if (active) {
        float* dqr = dq + head + (int64_t)i * D + off;
#pragma unroll
        for (int e = 0; e < kSlice; ++e) dqr[e] = gq[e];
    }
}

template <int D>
void launch_forward(const float* q, const float* k, const float* v, float* out, float* lse,
                    int batch_heads, int S, bool causal, float scale) {
    dim3 grid((S + kRows - 1) / kRows, batch_heads);
    size_t smem = (size_t)(2 * kTile * D) * sizeof(float);
    k_attention_forward<D><<<grid, kRows * (D / kSlice), smem>>>(q, k, v, out, lse, S, causal, scale);
    CUDA_CHECK(cudaGetLastError());
}

template <int D>
void launch_backward(const float* q, const float* k, const float* v, const float* dout, const float* lse,
                     const float* delta, float* dq, float* dk, float* dv, int batch_heads, int S, bool causal, float scale) {
    dim3 grid((S + kRows - 1) / kRows, batch_heads);
    int threads = kRows * (D / kSlice);
    size_t smem_kv = (size_t)(2 * kTile * D + 2 * kTile) * sizeof(float);
    k_attention_backward_kv<D><<<grid, threads, smem_kv>>>(q, k, v, dout, lse, delta, dk, dv, S, causal, scale);
    CUDA_CHECK(cudaGetLastError());
    size_t smem_q = (size_t)(2 * kTile * D) * sizeof(float);
    k_attention_backward_q<D><<<grid, threads, smem_q>>>(q, k, v, dout, lse, delta, dq, S, causal, scale);
    CUDA_CHECK(cudaGetLastError());
}

// Smallest tiled head dim holding D (D <= 128). Other head dims run the tiled kernels on copies
// zero-padded to it: zero columns add nothing to Q K^T and give zero output columns, so the
// results (and lse) are exactly those of the unpadded problem.
int padded_head_dim(int D) { return D <= 16 ? 16 : D <= 32 ? 32 : D <= 64 ? 64 : 128; }

// rows of D floats -> rows of Dp floats, zeros past D
void pad_rows(const float* src, float* dst, int64_t rows, int D, int Dp) {
    CUDA_CHECK(cudaMemsetAsync(dst, 0, (size_t)rows * Dp * sizeof(float)));
    CUDA_CHECK(cudaMemcpy2DAsync(dst, (size_t)Dp * sizeof(float), src, (size_t)D * sizeof(float), (size_t)D * sizeof(float),
                                 (size_t)rows, cudaMemcpyDeviceToDevice));
}

// rows of Dp floats -> their first D floats
void unpad_rows(const float* src, float* dst, int64_t rows, int D, int Dp) {
    CUDA_CHECK(cudaMemcpy2DAsync(dst, (size_t)D * sizeof(float), src, (size_t)Dp * sizeof(float), (size_t)D * sizeof(float),
                                 (size_t)rows, cudaMemcpyDeviceToDevice));
}

void tiled_forward(const float* q, const float* k, const float* v, float* out, float* lse, int bh, int S, int D,
                   bool causal, float scale) {
    switch (D) {
        case 16: launch_forward<16>(q, k, v, out, lse, bh, S, causal, scale); return;
        case 32: launch_forward<32>(q, k, v, out, lse, bh, S, causal, scale); return;
        case 64: launch_forward<64>(q, k, v, out, lse, bh, S, causal, scale); return;
        case 128: launch_forward<128>(q, k, v, out, lse, bh, S, causal, scale); return;
        default: break;
    }
    int Dp = padded_head_dim(D);
    int64_t rows = (int64_t)bh * S;
    size_t bytes = (size_t)rows * Dp * sizeof(float);
    DeviceBuffer qp(bytes), kp(bytes), vp(bytes), op(bytes);
    pad_rows(q, qp.f(), rows, D, Dp);
    pad_rows(k, kp.f(), rows, D, Dp);
    pad_rows(v, vp.f(), rows, D, Dp);
    tiled_forward(qp.f(), kp.f(), vp.f(), op.f(), lse, bh, S, Dp, causal, scale);
    unpad_rows(op.f(), out, rows, D, Dp);
}

// delta (rowwise dO . O) is computed by the caller from the unpadded tensors
void tiled_backward(const float* q, const float* k, const float* v, const float* dout, const float* lse, const float* delta,
                    float* dq, float* dk, float* dv, int bh, int S, int D, bool causal, float scale) {
    switch (D) {
        case 16: launch_backward<16>(q, k, v, dout, lse, delta, dq, dk, dv, bh, S, causal, scale); return;
        case 32: launch_backward<32>(q, k, v, dout, lse, delta, dq, dk, dv, bh, S, causal, scale); return;
        case 64: launch_backward<64>(q, k, v, dout, lse, delta, dq, dk, dv, bh, S, causal, scale); return;
        case 128: launch_backward<128>(q, k, v, dout, lse, delta, dq, dk, dv, bh, S, causal, scale); return;
        default: break;
    }
    int Dp = padded_head_dim(D);
    int64_t rows = (int64_t)bh * S;
    size_t bytes = (size_t)rows * Dp * sizeof(float);
    DeviceBuffer qp(bytes), kp(bytes), vp(bytes), dop(bytes), dqp(bytes), dkp(bytes), dvp(bytes);
    pad_rows(q, qp.f(), rows, D, Dp);
    pad_rows(k, kp.f(), rows, D, Dp);
    pad_rows(v, vp.f(), rows, D, Dp);
    pad_rows(dout, dop.f(), rows, D, Dp);
    tiled_backward(qp.f(), kp.f(), vp.f(), dop.f(), lse, delta, dqp.f(), dkp.f(), dvp.f(), bh, S, Dp, causal, scale);
    unpad_rows(dqp.f(), dq, rows, D, Dp);
    unpad_rows(dkp.f(), dk, rows, D, Dp);
    unpad_rows(dvp.f(), dv, rows, D, Dp);
}

// ---------------------------------------------------------------------------------------------
// GEMM path
// ---------------------------------------------------------------------------------------------

constexpr size_t kGemmScratchBytes = size_t(256) << 20;  // score matrices per chunk of heads
std::atomic<int> g_gemm_max_seq{2048};

// Heads per chunk so that score matrices of `scores` elements, taking `bytes_per_score` bytes each in total, fit
// the scratch budget
int heads_per_chunk(int bh, int64_t scores, size_t bytes_per_score) {
    size_t per_head = std::max<size_t>(1, bytes_per_score * (size_t)scores);
    return (int)std::max<size_t>(1, std::min<size_t>(bh, kGemmScratchBytes / per_head));
}

// Where one operand's matrices start, for a run of heads. Matrices of key/value heads serve `group` query heads
// each; a local operand is a scratch buffer holding the run's matrices one after another, `batch` apart.
struct PointerSpec {
    const char* base;
    int64_t batch, head;  // element strides
    int group;
    int elem;  // bytes per element
    bool local;
};
constexpr int kMaxSpecs = 12;
struct PointerSpecs {
    PointerSpec s[kMaxSpecs];
};

// For head first + i of a run of count heads (flat: b * heads + h), one pointer per spec at ptrs[spec * count + i]
__global__ void k_head_pointers(PointerSpecs specs, int n_specs, const void** ptrs, int first, int count, int heads) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int flat = first + i, b = flat / heads, h = flat - b * heads;
    for (int j = 0; j < n_specs; ++j) {
        const PointerSpec& p = specs.s[j];
        int64_t off = p.local ? (int64_t)i * p.batch : (int64_t)b * p.batch + (int64_t)(h / p.group) * p.head;
        ptrs[(int64_t)j * count + i] = p.base + off * p.elem;
    }
}

// Device arrays of matrix pointers for a run of heads, refilled per run
struct HeadPointers {
    DeviceBuffer buf;
    int count = 0;
    HeadPointers(int capacity, int n_specs) : buf((size_t)capacity * n_specs * sizeof(void*)) {}
    void fill(const PointerSpecs& specs, int n_specs, int first, int n, int heads) {
        count = n;
        k_head_pointers<<<(n + 127) / 128, 128>>>(specs, n_specs, static_cast<const void**>(buf.ptr), first, n, heads);
        CUDA_CHECK(cudaGetLastError());
    }
    // Spec j's pointers
    const void* const* operator()(int j) const { return static_cast<const void* const*>(buf.ptr) + (int64_t)j * count; }
    void* const* out(int j) const { return const_cast<void* const*>((*this)(j)); }
};

PointerSpec spec(const void* base, Layout l, int group, size_t elem) { return {static_cast<const char*>(base), l.batch, l.head, group, (int)elem, false}; }
PointerSpec scratch(const void* base, int64_t per_head, size_t elem) { return {static_cast<const char*>(base), per_head, 0, 1, (int)elem, true}; }

// Row-major C[i] = alpha op(A[i]) op(B[i]) + beta C[i] over pointer arrays: op(A) [m, k], op(B) [k, n], C [m, n].
// lda, ldb and ldc are the row strides of A ([m, k], or [k, m] with trans_a), B ([k, n] or [n, k]) and C as stored.
// cuBLAS is column-major, so this computes C^T = op(B)^T op(A)^T.
void gemm_heads(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const void* const* A, int64_t lda,
                const void* const* B, int64_t ldb, float beta, void* const* C, int64_t ldc, int batch, DType compute,
                DType c_dtype = DType::Float32) {
    gemm_pointer_batched(trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, alpha,
                         B, (int)ldb, A, (int)lda, beta, C, (int)ldc, batch, compute, c_dtype);
}

// GEMM element type for each compute dtype
template <typename T> constexpr DType gemm_dtype();
template <> constexpr DType gemm_dtype<float>() { return DType::Float32; }
template <> constexpr DType gemm_dtype<__half>() { return DType::Float16; }
template <> constexpr DType gemm_dtype<__nv_bfloat16>() { return DType::BFloat16; }

__device__ __forceinline__ void store_as(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_as(__half* p, float v) { *p = __float2half_rn(v); }
__device__ __forceinline__ void store_as(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

// A device array of io elements as a GEMM operand of type T: the array itself when it already has that
// type, else a rounded copy that lives as long as the operand. n is the array's whole extent: a converted
// operand must be dense (in any order of its dimensions), so the copy keeps its strides.
template <typename T>
struct Operand {
    std::unique_ptr<DeviceBuffer> copy;
    const T* ptr;
    Operand(const void* x, DType io, int64_t n) {
        if (io == gemm_dtype<T>()) {
            ptr = static_cast<const T*>(x);
        } else if constexpr (!std::is_same_v<T, float>) {
            copy = std::make_unique<DeviceBuffer>((size_t)n * sizeof(T));
            cast_from_float(static_cast<const float*>(x), copy->ptr, n, gemm_dtype<T>());
            ptr = static_cast<const T*>(copy->ptr);
        }
    }
};

// Second score buffer of type T for a chunk: none for float (the fp32 scores are overwritten in
// place), else a separate half-precision array the next GEMMs read
template <typename T>
struct ScoresAs {
    std::unique_ptr<DeviceBuffer> own;
    T* ptr;
    ScoresAs(float* fp32, size_t n) {
        if constexpr (std::is_same_v<T, float>) {
            ptr = fp32;
        } else {
            own = std::make_unique<DeviceBuffer>(n * sizeof(T));
            ptr = static_cast<T*>(own->ptr);
        }
    }
};

template <typename T>
constexpr size_t half_bytes() { return std::is_same_v<T, float> ? 0 : sizeof(T); }

int row_threads(int S) { return std::min(256, std::max(32, (S + 31) / 32 * 32)); }

int grid_for(int64_t n, int threads) {
    return (int)std::max<int64_t>(1, std::min<int64_t>((n + threads - 1) / threads, 1 << 20));  // grid-stride loops
}

// scores[head, i, j] += mask[...] over a chunk of heads starting at first_head
__global__ void k_attention_add_mask(float* scores, const float* mask, int64_t batch_stride, int64_t head_stride,
                                     int64_t query_stride, int64_t key_stride, int first_head, int heads, int Sq, int Sk,
                                     int64_t n) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t row = idx / Sk;
        int j = (int)(idx - row * Sk);
        int h = first_head + (int)(row / Sq), i = (int)(row % Sq);
        scores[idx] += mask[(h / heads) * batch_stride + (h % heads) * head_stride + i * query_stride + j * key_stride];
    }
}

// Over rows of fp32 scaled scores: probs = softmax(S) as T (in place when T is float), with keys
// past the last one the query may see masked to zero when causal; saves each row's log-sum-exp. One block
// per row (head * Sq + query).
template <typename T>
__global__ void k_attention_softmax(float* scores, T* probs, float* lse, int Sq, int Sk, bool causal, int past) {
    int64_t row = blockIdx.x;
    int i = (int)(row % Sq);
    float* r = scores + row * Sk;
    T* pr = probs + row * Sk;
    int n = causal ? min(Sk, i + past + 1) : Sk;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, r[j]);
    float row_max = block_reduce_max(m);
    __shared__ float s_max, s_inv;
    if (threadIdx.x == 0) s_max = row_max;
    __syncthreads();
    m = s_max;
    float l = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) l += expf(r[j] - m);
    float total = block_reduce_sum(l);
    if (threadIdx.x == 0) {
        s_inv = 1.0f / total;
        lse[row] = m + logf(total);
    }
    __syncthreads();
    float inv = s_inv;
    for (int j = threadIdx.x; j < Sk; j += blockDim.x) store_as(pr + j, (j < n) ? expf(r[j] - m) * inv : 0.0f);
}

// Over a chunk of heads, from fp32 scores S and dP: probs = P = exp(S - lse_i) and
// ds = dS = P * (dP - delta_i) * scale as T (in place over scores / dp when T is float), both zero
// past the last visible key when causal. lse and delta point at the chunk's first row.
template <typename T>
__global__ void k_attention_grad_scores(const float* scores, const float* dp, T* probs, T* ds, const float* lse,
                                        const float* delta, int64_t n, int Sq, int Sk, bool causal, int past, float scale) {
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t row = idx / Sk;
        int j = (int)(idx - row * Sk);
        int i = (int)(row % Sq);
        float p = 0.0f, g = 0.0f;
        if (!causal || j <= i + past) {
            p = expf(scores[idx] - lse[row]);
            g = p * (dp[idx] - delta[row]) * scale;
        }
        store_as(probs + idx, p);
        store_as(ds + idx, g);
    }
}

void add_mask(float* scores, const AttentionShape& s, int first_head, int64_t n) {
    if (!s.mask) return;
    k_attention_add_mask<<<grid_for(n, 256), 256>>>(scores, s.mask, s.mask_stride[0], s.mask_stride[1], s.mask_stride[2],
                                                   s.mask_stride[3], first_head, s.heads, s.queries, s.keys, n);
    CUDA_CHECK(cudaGetLastError());
}

// A key/value head's gradient from its query heads': src holds [count, S, D] per query head (contiguous) for the
// run of flat query heads starting at first, whole groups only; each group's sum, in fp32, goes to its key/value
// head (flat first / group + j) in dst, laid out as l
template <typename S, typename T>
__global__ void k_sum_groups(const S* src, T* dst, int first, int count, int kv_heads, int group, int Sk, int D, Layout l) {
    const int64_t per_head = (int64_t)Sk * D, n = (int64_t)(count / group) * per_head;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (int64_t)gridDim.x * blockDim.x) {
        int64_t j = idx / per_head, e = idx - j * per_head, i = e / D, d = e - i * D;
        float total = 0.0f;
        for (int g = 0; g < group; ++g) total += to_float(src[(j * group + g) * per_head + e]);
        int64_t kv = first / group + j, b = kv / kv_heads, h = kv - b * kv_heads;
        store_as(dst + b * l.batch + h * l.head + i * l.row + d, total);
    }
}

// T is the GEMM element type: float, or __half / __nv_bfloat16 under autocast. Scores, softmax and
// lse are fp32 either way; only the GEMM operands are rounded to T. Every operand may have its own layout
// (Layout), and key/value heads may serve several query heads: each GEMM is a batched one over pointers.
template <typename T>
void forward_gemm(const void* q, const void* k, const void* v, void* out, float* lse, const AttentionShape& s, DType io) {
    constexpr DType dt = gemm_dtype<T>();
    const int H = s.heads, Hkv = s.kv_heads > 0 ? s.kv_heads : H, group = H / Hkv;
    const int bh = s.batch * H, Sq = s.queries, Sk = s.keys, D = s.head_dim;
    const int64_t ss = (int64_t)Sq * Sk;
    const Layout lq = layout_of(s.q_strides, H, Sq, D), lk = layout_of(s.k_strides, Hkv, Sk, D),
                 lv = layout_of(s.v_strides, Hkv, Sk, D), lo = layout_of(s.o_strides, H, Sq, D);
    Operand<T> qh(q, io, (int64_t)bh * Sq * D), kh(k, io, (int64_t)s.batch * Hkv * Sk * D), vh(v, io, (int64_t)s.batch * Hkv * Sk * D);
    const size_t elem = dtype_size(io);
    int chunk = heads_per_chunk(bh, ss, sizeof(float) + half_bytes<T>());
    DeviceBuffer scores((size_t)(chunk * ss) * sizeof(float));
    ScoresAs<T> probs(scores.f(), (size_t)(chunk * ss));
    HeadPointers ptrs(chunk, 6);
    for (int h0 = 0; h0 < bh; h0 += chunk) {
        int hc = std::min(chunk, bh - h0);
        PointerSpecs ps{};
        ps.s[0] = spec(qh.ptr, lq, 1, sizeof(T));
        ps.s[1] = spec(kh.ptr, lk, group, sizeof(T));
        ps.s[2] = scratch(scores.f(), ss, sizeof(float));
        ps.s[3] = scratch(probs.ptr, ss, sizeof(T));
        ps.s[4] = spec(vh.ptr, lv, group, sizeof(T));
        ps.s[5] = spec(out, lo, 1, elem);
        ptrs.fill(ps, 6, h0, hc, H);
        gemm_heads(false, true, Sq, Sk, D, s.scale, ptrs(0), lq.row, ptrs(1), lk.row, 0.0f, ptrs.out(2), Sk, hc, dt);
        add_mask(scores.f(), s, h0, hc * ss);
        k_attention_softmax<T><<<(unsigned)(hc * Sq), row_threads(Sk)>>>(scores.f(), probs.ptr, lse + (int64_t)h0 * Sq,
                                                                        Sq, Sk, s.causal, s.past);
        CUDA_CHECK(cudaGetLastError());
        gemm_heads(false, false, Sq, D, Sk, 1.0f, ptrs(3), Sk, ptrs(4), lv.row, 0.0f, ptrs.out(5), lo.row, hc, dt, io);
    }
}

template <typename T>
void backward_gemm(const void* q, const void* k, const void* v, const void* dout, const float* lse, const float* delta,
                   void* dq, void* dk, void* dv, const AttentionShape& s, DType io) {
    constexpr DType dt = gemm_dtype<T>();
    const int H = s.heads, Hkv = s.kv_heads > 0 ? s.kv_heads : H, group = H / Hkv;
    const int bh = s.batch * H, Sq = s.queries, Sk = s.keys, D = s.head_dim;
    const int64_t ss = (int64_t)Sq * Sk, kv_elems = (int64_t)s.batch * Hkv * Sk * D;
    const Layout lq = layout_of(s.q_strides, H, Sq, D), lk = layout_of(s.k_strides, Hkv, Sk, D),
                 lv = layout_of(s.v_strides, Hkv, Sk, D), ldo = layout_of(s.do_strides, H, Sq, D);
    Operand<T> qh(q, io, (int64_t)bh * Sq * D), kh(k, io, kv_elems), vh(v, io, kv_elems), doh(dout, io, (int64_t)bh * Sq * D);
    const size_t elem = dtype_size(io);
    int chunk = heads_per_chunk(bh, ss, 2 * (sizeof(float) + half_bytes<T>()));
    chunk = std::max(group, chunk / group * group);  // whole groups, so each key/value head's sum is in one run
    DeviceBuffer scores((size_t)(chunk * ss) * sizeof(float)), dp((size_t)(chunk * ss) * sizeof(float));
    ScoresAs<T> probs(scores.f(), (size_t)(chunk * ss)), ds(dp.f(), (size_t)(chunk * ss));
    // With shared key/value heads, dK and dV are first formed per query head (in T, one batched GEMM each), then
    // each group is summed in fp32 into the key/value head it served
    const bool sum_group = group > 1;
    const int64_t per_head = (int64_t)Sk * D;
    DeviceBuffer dk_heads(sum_group && dk ? (size_t)(chunk * per_head) * sizeof(T) : 0),
                 dv_heads(sum_group && dv ? (size_t)(chunk * per_head) * sizeof(T) : 0);
    const DType kv_out = sum_group ? dt : io;
    HeadPointers ptrs(chunk, 11);
    for (int h0 = 0; h0 < bh; h0 += chunk) {
        int hc = std::min(chunk, bh - h0);
        PointerSpecs ps{};
        ps.s[0] = spec(qh.ptr, lq, 1, sizeof(T));
        ps.s[1] = spec(kh.ptr, lk, group, sizeof(T));
        ps.s[2] = spec(vh.ptr, lv, group, sizeof(T));
        ps.s[3] = spec(doh.ptr, ldo, 1, sizeof(T));
        ps.s[4] = scratch(scores.f(), ss, sizeof(float));
        ps.s[5] = scratch(dp.f(), ss, sizeof(float));
        ps.s[6] = scratch(probs.ptr, ss, sizeof(T));
        ps.s[7] = scratch(ds.ptr, ss, sizeof(T));
        // A gradient that is not wanted gets some valid address; its GEMMs are skipped
        auto either = [](const void* p, const void* other) { return p ? p : other; };
        ps.s[8] = spec(either(dq, qh.ptr), lq, 1, elem);
        ps.s[9] = sum_group ? scratch(dk_heads.ptr, per_head, sizeof(T)) : spec(either(dk, kh.ptr), lk, 1, elem);
        ps.s[10] = sum_group ? scratch(dv_heads.ptr, per_head, sizeof(T)) : spec(either(dv, vh.ptr), lv, 1, elem);
        ptrs.fill(ps, 11, h0, hc, H);
        gemm_heads(false, true, Sq, Sk, D, s.scale, ptrs(0), lq.row, ptrs(1), lk.row, 0.0f, ptrs.out(4), Sk, hc, dt);
        int64_t n = hc * ss;
        add_mask(scores.f(), s, h0, n);
        gemm_heads(false, true, Sq, Sk, D, 1.0f, ptrs(3), ldo.row, ptrs(2), lv.row, 0.0f, ptrs.out(5), Sk, hc, dt);
        k_attention_grad_scores<T><<<grid_for(n, 256), 256>>>(scores.f(), dp.f(), probs.ptr, ds.ptr,
                                                             lse + (int64_t)h0 * Sq, delta + (int64_t)h0 * Sq,
                                                             n, Sq, Sk, s.causal, s.past, s.scale);
        CUDA_CHECK(cudaGetLastError());
        if (dv) gemm_heads(true, false, Sk, D, Sq, 1.0f, ptrs(6), Sk, ptrs(3), ldo.row, 0.0f, ptrs.out(10),
                           sum_group ? D : lv.row, hc, dt, kv_out);  // P^T dO
        if (dk) gemm_heads(true, false, Sk, D, Sq, 1.0f, ptrs(7), Sk, ptrs(0), lq.row, 0.0f, ptrs.out(9),
                           sum_group ? D : lk.row, hc, dt, kv_out);  // dS^T Q
        if (dq) gemm_heads(false, false, Sq, D, Sk, 1.0f, ptrs(7), Sk, ptrs(1), lk.row, 0.0f, ptrs.out(8), lq.row, hc, dt, io);  // dS K
        if (sum_group) {
            int64_t sums = (int64_t)(hc / group) * per_head;
            DG_CUDA_DISPATCH_FLOAT(io, "cuda::attention_backward", {
                if (dk) k_sum_groups<T, scalar_t><<<grid_for(sums, 256), 256>>>(static_cast<const T*>(dk_heads.ptr), static_cast<scalar_t*>(dk), h0, hc, Hkv, group, Sk, D, lk);
                if (dv) k_sum_groups<T, scalar_t><<<grid_for(sums, 256), 256>>>(static_cast<const T*>(dv_heads.ptr), static_cast<scalar_t*>(dv), h0, hc, Hkv, group, Sk, D, lv);
            });
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Flash path: the GEMM path's forward without its score matrices (fp16 on tensor cores, sm 7.0+)
// ---------------------------------------------------------------------------------------------
//
// A block owns kBr = 64 query rows of one head, a warp 16 of them. Key and value rows stream through shared memory
// kBc = 32 at a time, and every product runs as 16x16x16 WMMA tiles with fp32 accumulation. Two passes over the
// keys: the first finds each row's maximum and sum (the log-sum-exp), the second forms P = exp(S - lse) exactly,
// rounds it to fp16 as the GEMM path does, and accumulates P V in registers, so the output never needs rescaling.
// The scores are recomputed in the second pass instead of stored: memory stays linear in the sequence length.
// Masks, causality with past keys, shared key/value heads and strided layouts are those of the GEMM path, whose
// backward pass follows (it recomputes the scores from q, k and lse).

namespace flash {

using namespace nvcuda;

constexpr int kWarps = 4, kBr = 16 * kWarps, kBc = 32;

template <int D>
struct Smem {
    static constexpr int kLd = D + 8;     // halves per Q, K or V row (padded against bank conflicts)
    static constexpr int kSLd = kBc + 4;  // floats per score row
    static constexpr int kPLd = kBc + 8;  // halves per probability row
    static constexpr size_t q_bytes = (size_t)kBr * kLd * 2, kv_bytes = (size_t)2 * kBc * kLd * 2;
    static constexpr size_t tiles = q_bytes > kv_bytes ? q_bytes : kv_bytes;  // Q first, then K and V in its place
    static constexpr size_t s_bytes = (size_t)kBr * kSLd * 4, p_bytes = (size_t)kBr * kPLd * 2;
    static constexpr size_t bytes = tiles + s_bytes + p_bytes;
};

// Rows row0 .. row0 + rows - 1 of a head (rows `stride` elements apart) into shared memory, 16 bytes at a time,
// zeros past `limit`
template <int D>
__device__ __forceinline__ void load_rows(__half* dst, const __half* src, int64_t stride, int row0, int rows, int limit) {
    constexpr int V = D / 8;
    for (int idx = threadIdx.x; idx < rows * V; idx += blockDim.x) {
        int r = idx / V, c = idx - r * V;
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (row0 + r < limit) val = *reinterpret_cast<const uint4*>(src + (int64_t)(row0 + r) * stride + c * 8);
        *reinterpret_cast<uint4*>(dst + r * Smem<D>::kLd + c * 8) = val;
    }
}

// grid (batch * heads, query blocks); blockDim kWarps * 32
template <int D>
__global__ void __launch_bounds__(kWarps * 32) k_forward(const __half* q, const __half* k, const __half* v, __half* out,
                                                         float* lse, Layout lq, Layout lk, Layout lv, Layout lo, int H,
                                                         int group, int Sq, int Sk, float scale, bool causal, int past,
                                                         const float* mask, int64_t ms0, int64_t ms1, int64_t ms2, int64_t ms3) {
    using L = Smem<D>;
    constexpr int KD = D / 16;
    extern __shared__ __align__(128) unsigned char smem[];
    __half* Ks = reinterpret_cast<__half*>(smem);
    __half* Vs = Ks + kBc * L::kLd;
    float* Ss = reinterpret_cast<float*>(smem + L::tiles);
    __half* Ps = reinterpret_cast<__half*>(smem + L::tiles + L::s_bytes);

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int bh = blockIdx.x, b = bh / H, h = bh - b * H, hk = h / group;
    const int i0 = (gridDim.y - 1 - blockIdx.y) * kBr;  // the longest causal rows first
    const __half* kh = k + b * lk.batch + hk * lk.head;
    const __half* vh = v + b * lv.batch + hk * lv.head;

    // This warp's 16 query rows as WMMA operands, kept in registers
    load_rows<D>(Ks, q + b * lq.batch + h * lq.head, lq.row, i0, kBr, Sq);
    __syncthreads();
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qf[KD];
#pragma unroll
    for (int kk = 0; kk < KD; ++kk) wmma::load_matrix_sync(qf[kk], Ks + warp * 16 * L::kLd + kk * 16, L::kLd);

    // A lane holds one of the warp's rows and half of each tile's 32 keys
    const int r = lane / 2, part = lane % 2;
    const int i = i0 + warp * 16 + r;
    float* srow = Ss + (warp * 16 + r) * L::kSLd + part * 16;
    __half* prow = Ps + (warp * 16 + r) * L::kPLd + part * 16;
    const float* mrow = mask ? mask + b * ms0 + h * ms1 + (int64_t)min(i, Sq - 1) * ms2 : nullptr;
    const int key_end = causal ? min(Sk, i0 + kBr + past) : Sk;

    // Scaled, masked scores of the warp's rows against keys j0 .. j0 + 31 (in Ks): this lane's 16 of them
    auto scores = [&](int j0, float (&sv)[16]) {
#pragma unroll
        for (int t = 0; t < kBc / 16; ++t) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < KD; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kf;  // K^T
                wmma::load_matrix_sync(kf, Ks + t * 16 * L::kLd + kk * 16, L::kLd);
                wmma::mma_sync(acc, qf[kk], kf, acc);
            }
            wmma::store_matrix_sync(Ss + warp * 16 * L::kSLd + t * 16, acc, L::kSLd, wmma::mem_row_major);
        }
        __syncwarp();
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            int j = j0 + part * 16 + c;
            bool visible = j < Sk && (!causal || j <= i + past);
            float x = srow[c] * scale;
            if (mrow && j < Sk) x += mrow[j * ms3];
            sv[c] = visible ? x : -INFINITY;
        }
        __syncwarp();
    };

    // Pass 1: each row's maximum and sum
    float m = -INFINITY, l = 0.0f;
    for (int j0 = 0; j0 < key_end; j0 += kBc) {
        __syncthreads();
        load_rows<D>(Ks, kh, lk.row, j0, kBc, Sk);
        __syncthreads();
        float sv[16];
        scores(j0, sv);
        float tmax = -INFINITY;
#pragma unroll
        for (int c = 0; c < 16; ++c) tmax = fmaxf(tmax, sv[c]);
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        const float m_new = fmaxf(m, tmax);
        const float base = m_new == -INFINITY ? 0.0f : m_new;  // a row masked so far adds nothing
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 16; ++c) sum += expf(sv[c] - base);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        l = (m == -INFINITY ? 0.0f : l * expf(m - base)) + sum;
        m = m_new;
    }
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f, mb = m == -INFINITY ? 0.0f : m;

    // Pass 2: O = P V with P = exp(S - m) / l
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> of[KD];
#pragma unroll
    for (int dd = 0; dd < KD; ++dd) wmma::fill_fragment(of[dd], 0.0f);
    for (int j0 = 0; j0 < key_end; j0 += kBc) {
        __syncthreads();
        load_rows<D>(Ks, kh, lk.row, j0, kBc, Sk);
        load_rows<D>(Vs, vh, lv.row, j0, kBc, Sk);
        __syncthreads();
        float sv[16];
        scores(j0, sv);
#pragma unroll
        for (int c = 0; c < 16; ++c) prow[c] = __float2half_rn(expf(sv[c] - mb) * inv_l);
        __syncwarp();
#pragma unroll
        for (int t = 0; t < kBc / 16; ++t) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf;
            wmma::load_matrix_sync(pf, Ps + warp * 16 * L::kPLd + t * 16, L::kPLd);
#pragma unroll
            for (int dd = 0; dd < KD; ++dd) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vf;
                wmma::load_matrix_sync(vf, Vs + t * 16 * L::kLd + dd * 16, L::kLd);
                wmma::mma_sync(of[dd], pf, vf, of[dd]);
            }
        }
    }

    // The output through this warp's score rows, 16 columns at a time; the row's log-sum-exp
    __half* orow = out + b * lo.batch + h * lo.head + (int64_t)i * lo.row;
    float* tile_row = Ss + (warp * 16 + r) * L::kSLd + part * 8;
#pragma unroll
    for (int dd = 0; dd < KD; ++dd) {
        __syncwarp();
        wmma::store_matrix_sync(Ss + warp * 16 * L::kSLd, of[dd], L::kSLd, wmma::mem_row_major);
        __syncwarp();
        if (i < Sq) {
            __align__(16) __half vals[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) vals[c] = __float2half_rn(tile_row[c]);
            *reinterpret_cast<uint4*>(orow + dd * 16 + part * 8) = *reinterpret_cast<const uint4*>(vals);
        }
    }
    if (part == 0 && i < Sq) lse[(int64_t)bh * Sq + i] = m + logf(l);
}

template <int D>
void launch(const void* q, const void* k, const void* v, void* out, float* lse, const AttentionShape& s, Layout lq,
            Layout lk, Layout lv, Layout lo, int group) {
    dim3 grid((unsigned)(s.batch * s.heads), (unsigned)((s.queries + kBr - 1) / kBr));
    k_forward<D><<<grid, kWarps * 32, Smem<D>::bytes>>>(
        static_cast<const __half*>(q), static_cast<const __half*>(k), static_cast<const __half*>(v), static_cast<__half*>(out),
        lse, lq, lk, lv, lo, s.heads, group, s.queries, s.keys, s.scale, s.causal, s.past, s.mask, s.mask_stride[0],
        s.mask_stride[1], s.mask_stride[2], s.mask_stride[3]);
    CUDA_CHECK(cudaGetLastError());
}

bool tensor_cores() {
    static int major = -1;
    if (major < 0) {
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    }
    return major >= 7;
}

}  // namespace flash

std::atomic<bool> g_flash{true};

// The flash forward when it can run: fp16 in and out, head dims a multiple of 16 up to 128, rows 16-byte aligned.
// Returns false (having done nothing) otherwise.
bool forward_flash(const void* q, const void* k, const void* v, void* out, float* lse, const AttentionShape& s,
                   DType compute, DType io) {
    const int D = s.head_dim;
    if (!g_flash || compute != DType::Float16 || io != DType::Float16 || D < 16 || D > 128 || D % 16 != 0) return false;
    if ((int64_t)s.batch * s.heads > INT32_MAX || !flash::tensor_cores()) return false;
    const int H = s.heads, Hkv = s.kv_heads > 0 ? s.kv_heads : H;
    const Layout lq = layout_of(s.q_strides, H, s.queries, D), lk = layout_of(s.k_strides, Hkv, s.keys, D),
                 lv = layout_of(s.v_strides, Hkv, s.keys, D), lo = layout_of(s.o_strides, H, s.queries, D);
    auto aligned = [](const void* p, Layout l) {
        return (reinterpret_cast<uintptr_t>(p) & 15u) == 0 && l.batch % 8 == 0 && l.head % 8 == 0 && l.row % 8 == 0;
    };
    if (!aligned(q, lq) || !aligned(k, lk) || !aligned(v, lv) || !aligned(out, lo)) return false;
    const int group = H / Hkv;
    switch (D) {
        case 16: flash::launch<16>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 32: flash::launch<32>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 48: flash::launch<48>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 64: flash::launch<64>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 80: flash::launch<80>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 96: flash::launch<96>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        case 112: flash::launch<112>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
        default: flash::launch<128>(q, k, v, out, lse, s, lq, lk, lv, lo, group); return true;
    }
}

}  // namespace

void set_attention_gemm_max_seq(int seq_len) { g_gemm_max_seq = seq_len; }
void set_attention_flash(bool enabled) { g_flash = enabled; }
bool attention_flash() { return g_flash; }
int attention_gemm_max_seq() { return g_gemm_max_seq; }

// Past the GEMM limit the tiled kernels keep memory linear in seq. They only know square self-attention with head
// dims up to 128; everything else takes the GEMM path anyway, a chunk of heads (at least one) at a time.
AttentionImpl attention_impl(const AttentionShape& s) {
    bool plain = (s.kv_heads == 0 || s.kv_heads == s.heads) &&
                 std::all_of(s.q_strides, s.q_strides + 3, [](int64_t x) { return x == 0; }) &&
                 std::all_of(s.k_strides, s.k_strides + 3, [](int64_t x) { return x == 0; }) &&
                 std::all_of(s.v_strides, s.v_strides + 3, [](int64_t x) { return x == 0; }) &&
                 std::all_of(s.o_strides, s.o_strides + 3, [](int64_t x) { return x == 0; }) &&
                 std::all_of(s.do_strides, s.do_strides + 3, [](int64_t x) { return x == 0; });
    bool tiled = plain && s.queries == s.keys && s.past == 0 && !s.mask && s.queries > g_gemm_max_seq && s.head_dim <= 128;
    return tiled ? AttentionImpl::Tiled : AttentionImpl::Gemm;
}

static void check_attention_dtypes(DType compute, DType io, AttentionImpl impl) {
    if (compute != DType::Float32 && compute != DType::Float16 && compute != DType::BFloat16) {
        throw std::runtime_error("cuda attention: compute dtype must be Float32, Float16 or BFloat16");
    }
    if (io != DType::Float32 && (io != compute || impl != AttentionImpl::Gemm)) {
        throw std::runtime_error("cuda attention: tensors must be Float32, or of the compute dtype on the GEMM path");
    }
}

AttentionImpl attention_forward(const void* q, const void* k, const void* v, void* out, float* lse,
                                const AttentionShape& s, DType compute, DType io) {
    int bh = s.batch * s.heads;
    AttentionImpl impl = attention_impl(s);
    check_attention_dtypes(compute, io, impl);
    if (bh == 0 || s.queries == 0) return impl;
    if (s.keys == 0) throw std::invalid_argument("attention: there are no keys to attend to");
    if (impl == AttentionImpl::Tiled) {
        tiled_forward(static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
                      static_cast<float*>(out), lse, bh, s.queries, s.head_dim, s.causal, s.scale);
        return impl;
    }
    if (forward_flash(q, k, v, out, lse, s, compute, io)) return impl;  // the GEMM path's backward follows it
    switch (compute) {
        case DType::Float16: forward_gemm<__half>(q, k, v, out, lse, s, io); break;
        case DType::BFloat16: forward_gemm<__nv_bfloat16>(q, k, v, out, lse, s, io); break;
        default: forward_gemm<float>(q, k, v, out, lse, s, io); break;
    }
    return impl;
}

void attention_backward(const void* q, const void* k, const void* v, const void* out, const void* dout,
                        const float* lse, void* dq, void* dk, void* dv, const AttentionShape& s, AttentionImpl impl,
                        DType compute, DType io) {
    int bh = s.batch * s.heads;
    check_attention_dtypes(compute, io, impl);
    if (bh == 0 || s.queries == 0) return;
    int64_t rows = (int64_t)bh * s.queries;
    DeviceBuffer delta((size_t)rows * sizeof(float));
    const Layout lo = layout_of(s.o_strides, s.heads, s.queries, s.head_dim), ldo = layout_of(s.do_strides, s.heads, s.queries, s.head_dim);
    DG_CUDA_DISPATCH_FLOAT(io, "cuda::attention_backward", {
        k_attention_delta<scalar_t><<<(unsigned)((rows * 32 + 255) / 256), 256>>>(
            static_cast<const scalar_t*>(out), static_cast<const scalar_t*>(dout), delta.f(), rows, s.head_dim, s.heads,
            s.queries, lo, ldo);
    });
    CUDA_CHECK(cudaGetLastError());
    if (impl == AttentionImpl::Tiled) {
        tiled_backward(static_cast<const float*>(q), static_cast<const float*>(k), static_cast<const float*>(v),
                       static_cast<const float*>(dout), lse, delta.f(), static_cast<float*>(dq), static_cast<float*>(dk),
                       static_cast<float*>(dv), bh, s.queries, s.head_dim, s.causal, s.scale);
        return;
    }
    switch (compute) {
        case DType::Float16: backward_gemm<__half>(q, k, v, dout, lse, delta.f(), dq, dk, dv, s, io); break;
        case DType::BFloat16: backward_gemm<__nv_bfloat16>(q, k, v, dout, lse, delta.f(), dq, dk, dv, s, io); break;
        default: backward_gemm<float>(q, k, v, dout, lse, delta.f(), dq, dk, dv, s, io); break;
    }
}

}  // namespace cuda

#endif  // USE_CUDA
