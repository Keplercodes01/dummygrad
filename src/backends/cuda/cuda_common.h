#pragma once

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "types.h"
#include "autocast.h"
#include <stdexcept>
#include <string>
#include <unordered_map>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + " - " + cudaGetErrorString(err)); \
        } \
    } while (0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = (call); \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" + \
                                     std::to_string(__LINE__) + " - code " + std::to_string(status)); \
        } \
    } while (0)

inline cublasHandle_t get_cublas_handle() {
    int dev = 0;
    cudaGetDevice(&dev);
    static thread_local std::unordered_map<int, cublasHandle_t> handles;
    auto it = handles.find(dev);
    cublasHandle_t handle = nullptr;
    if (it == handles.end()) {
        CUBLAS_CHECK(cublasCreate(&handle));
        handles[dev] = handle;
    } else {
        handle = it->second;
    }
    // TF32 tensor cores for Float32 GEMMs only when allowed (set_allow_tf32)
    CUBLAS_CHECK(cublasSetMathMode(handle, allow_tf32() ? CUBLAS_TF32_TENSOR_OP_MATH : CUBLAS_DEFAULT_MATH));
    return handle;
}

// cuBLAS strided-batched GEMM, column-major: C = alpha op_a(A) op_b(B) + beta C. A and B are fp32, or
// both of the compute dtype: Float16/BFloat16 run on tensor cores and accumulate in fp32. C is fp32, or
// with c_dtype = compute rounded to it once, at the end. Float32 runs SGEMM, on TF32 tensor cores only with set_allow_tf32(true) (see the math mode
// above). batch == 1 ignores the strides.
inline void gemm_strided_batched(cublasOperation_t op_a, cublasOperation_t op_b, int m, int n, int k, float alpha,
                                 const void* A, int lda, long long stride_a, const void* B, int ldb, long long stride_b,
                                 float beta, void* C, int ldc, long long stride_c, int batch, DType compute,
                                 DType c_dtype = DType::Float32) {
    if (c_dtype != DType::Float32 && c_dtype != compute) {
        throw std::runtime_error("gemm_strided_batched: the output must be Float32 or the compute dtype");
    }
    cublasHandle_t handle = get_cublas_handle();
    if (compute == DType::Float32) {
        const float* a = static_cast<const float*>(A);
        const float* b = static_cast<const float*>(B);
        if (batch == 1) {
            CUBLAS_CHECK(cublasSgemm(handle, op_a, op_b, m, n, k, &alpha, a, lda, b, ldb, &beta, static_cast<float*>(C), ldc));
        } else {
            CUBLAS_CHECK(cublasSgemmStridedBatched(handle, op_a, op_b, m, n, k, &alpha, a, lda, stride_a,
                                                   b, ldb, stride_b, &beta, static_cast<float*>(C), ldc, stride_c, batch));
        }
        return;
    }
    if (compute != DType::Float16 && compute != DType::BFloat16) {
        throw std::runtime_error("gemm_strided_batched: compute dtype must be Float32, Float16 or BFloat16");
    }
    cudaDataType_t type = compute == DType::Float16 ? CUDA_R_16F : CUDA_R_16BF;
    cudaDataType_t c_type = c_dtype == DType::Float32 ? CUDA_R_32F : type;
    if (batch == 1) {
        CUBLAS_CHECK(cublasGemmEx(handle, op_a, op_b, m, n, k, &alpha, A, type, lda, B, type, ldb,
                                  &beta, C, c_type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else {
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(handle, op_a, op_b, m, n, k, &alpha, A, type, lda, stride_a,
                                                B, type, ldb, stride_b, &beta, C, c_type, ldc, stride_c,
                                                batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
}

// cuBLAS batched GEMM over device arrays of matrix pointers, column-major: C[i] = alpha op_a(A[i]) op_b(B[i]) +
// beta C[i]. The matrices may sit anywhere (two strides, or a key/value head shared by several query heads);
// dtypes as in gemm_strided_batched.
inline void gemm_pointer_batched(cublasOperation_t op_a, cublasOperation_t op_b, int m, int n, int k, float alpha,
                                 const void* const* A, int lda, const void* const* B, int ldb, float beta,
                                 void* const* C, int ldc, int batch, DType compute, DType c_dtype = DType::Float32) {
    if (c_dtype != DType::Float32 && c_dtype != compute) {
        throw std::runtime_error("gemm_pointer_batched: the output must be Float32 or the compute dtype");
    }
    if (batch == 0) return;
    cublasHandle_t handle = get_cublas_handle();
    if (compute == DType::Float32) {
        CUBLAS_CHECK(cublasSgemmBatched(handle, op_a, op_b, m, n, k, &alpha, reinterpret_cast<const float* const*>(A), lda,
                                        reinterpret_cast<const float* const*>(B), ldb, &beta,
                                        reinterpret_cast<float* const*>(C), ldc, batch));
        return;
    }
    if (compute != DType::Float16 && compute != DType::BFloat16) {
        throw std::runtime_error("gemm_pointer_batched: compute dtype must be Float32, Float16 or BFloat16");
    }
    cudaDataType_t type = compute == DType::Float16 ? CUDA_R_16F : CUDA_R_16BF;
    cudaDataType_t c_type = c_dtype == DType::Float32 ? CUDA_R_32F : type;
    CUBLAS_CHECK(cublasGemmBatchedEx(handle, op_a, op_b, m, n, k, &alpha, A, type, lda, B, type, ldb, &beta, C, c_type, ldc,
                                     batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

#endif
