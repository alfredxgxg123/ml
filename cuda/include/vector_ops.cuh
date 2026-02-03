#pragma once

#include <cuda_runtime.h>

namespace cuda {

/**
 * Vector Operations on GPU
 *
 * YOU NEED TO IMPLEMENT:
 * - Element-wise addition
 * - Element-wise multiplication
 * - Dot product
 * - Vector norm
 *
 * Key CUDA Concepts:
 * - Kernel launch: kernel<<<blocks, threads>>>(args)
 * - Thread indexing: blockIdx, blockDim, threadIdx
 * - Memory management: cudaMalloc, cudaMemcpy, cudaFree
 */

/**
 * Vector addition: c = a + b
 *
 * CUDA kernel implementation:
 * Each thread computes one element
 *
 * YOU NEED TO IMPLEMENT:
 * 1. Kernel function: vectorAddKernel
 * 2. Host function: vectorAdd (allocate memory, launch kernel, copy back)
 *
 * Steps:
 * 1. Allocate device memory
 * 2. Copy data host -> device
 * 3. Launch kernel with proper grid/block size
 * 4. Copy result device -> host
 * 5. Free device memory
 *
 * Grid/block sizing:
 * - threads_per_block = 256 (typical)
 * - num_blocks = (n + threads_per_block - 1) / threads_per_block
 */
void vectorAdd(const float* a, const float* b, float* c, int n);

/**
 * Element-wise multiplication: c = a * b
 *
 * Similar to vectorAdd, but multiply instead of add
 */
void vectorMultiply(const float* a, const float* b, float* c, int n);

/**
 * Dot product: result = sum(a[i] * b[i])
 *
 * More complex - requires reduction!
 *
 * YOU NEED TO IMPLEMENT:
 * 1. Element-wise multiply
 * 2. Parallel reduction to sum results
 *
 * Reduction pattern:
 * - Each thread computes partial sum
 * - Use shared memory for block-level reduction
 * - Atomic operations or multiple kernel launches
 */
float vectorDot(const float* a, const float* b, int n);

/**
 * Vector norm (L2): result = sqrt(sum(a[i]^2))
 *
 * YOU NEED TO IMPLEMENT:
 * 1. Square each element
 * 2. Reduce to sum
 * 3. Take square root
 */
float vectorNorm(const float* a, int n);

/**
 * Scalar multiplication: b = alpha * a
 */
void vectorScale(const float* a, float alpha, float* b, int n);

// Internal kernels (you implement these)
__global__ void vectorAddKernel(const float* a, const float* b, float* c, int n);
__global__ void vectorMultiplyKernel(const float* a, const float* b, float* c, int n);
__global__ void vectorScaleKernel(const float* a, float alpha, float* b, int n);
__global__ void dotProductKernel(const float* a, const float* b, float* partial_sums, int n);

} // namespace cuda
