// Dequantization of int8 (per-column scale) and 4-bit NF4 (per-block absmax) weights into fp32, fp16 or
// bf16, for quantized Linear layers (nn/quant_weight.h). One thread per output element; the result is
// rounded once to the output dtype.

#include "cuda_ops.cuh"
#include "cuda_common.h"
#include "cuda_dtype.cuh"

#include <cstdint>

#ifdef USE_CUDA

namespace cuda {

namespace {

// The 16 NF4 levels (Dettmers et al., 2023): quantiles of a standard normal, scaled to [-1, 1]
__constant__ float kNF4[16] = {-1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
                               -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
                               0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
                               0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f};

template <typename T>
__global__ void k_dequantize_int8(const int8_t* q, const float* scale, T* out, int64_t rows, int64_t cols) {
    int64_t n = rows * cols;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        out[i] = from_float<T>((float)q[i] * scale[i % cols]);
    }
}

template <typename T>
__global__ void k_dequantize_nf4(const uint8_t* packed, const float* absmax, T* out, int64_t n, int64_t block) {
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        uint8_t byte = packed[i >> 1];
        int code = (i & 1) ? (byte >> 4) : (byte & 0x0f);
        out[i] = from_float<T>(kNF4[code] * absmax[i / block]);
    }
}

int quant_grid(int64_t n) {
    int64_t blocks = (n + 255) / 256;
    return (int)(blocks < 1 ? 1 : (blocks > (1 << 20) ? (1 << 20) : blocks));
}

}  // namespace

void dequantize_int8(const int8_t* q, const float* scale, void* out, DType out_dtype, int64_t rows, int64_t cols) {
    if (rows * cols == 0) return;
    DG_CUDA_DISPATCH_FLOAT(out_dtype, "cuda::dequantize_int8", {
        k_dequantize_int8<scalar_t><<<quant_grid(rows * cols), 256>>>(q, scale, static_cast<scalar_t*>(out), rows, cols);
    });
    CUDA_CHECK(cudaGetLastError());
}

void dequantize_nf4(const uint8_t* packed, const float* absmax, void* out, DType out_dtype, int64_t n, int64_t block) {
    if (n == 0) return;
    DG_CUDA_DISPATCH_FLOAT(out_dtype, "cuda::dequantize_nf4", {
        k_dequantize_nf4<scalar_t><<<quant_grid(n), 256>>>(packed, absmax, static_cast<scalar_t*>(out), n, block);
    });
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda

#endif
