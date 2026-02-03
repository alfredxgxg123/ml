#pragma once

#include <cuda_runtime.h>

namespace cuda {

/**
 * Matrix Operations on GPU
 *
 * YOU NEED TO IMPLEMENT:
 * - Matrix multiplication (naive and tiled)
 * - Matrix transpose
 * - Matrix addition
 *
 * Key concepts:
 * - 2D grid and block dimensions
 * - Shared memory for tiling
 * - Memory coalescing
 */

/**
 * Matrix multiplication: C = A * B
 * A: (m x k), B: (k x n), C: (m x n)
 *
 * Naive implementation:
 * Each thread computes one element of C
 * C[i][j] = sum(A[i][k] * B[k][j]) for k = 0..K-1
 *
 * YOU NEED TO IMPLEMENT:
 * 1. 2D thread indexing
 * 2. Dot product for each output element
 * 3. Handle matrix dimensions
 *
 * Grid/block sizing:
 * - 2D blocks: (16, 16) threads
 * - 2D grid: ((n+15)/16, (m+15)/16) blocks
 */
void matrixMultiply(const float* A, const float* B, float* C,
                   int m, int k, int n);

/**
 * Tiled matrix multiplication (faster!)
 *
 * Uses shared memory to reduce global memory access
 *
 * YOU NEED TO IMPLEMENT:
 * 1. Load tiles into shared memory
 * 2. Synchronize threads (__syncthreads())
 * 3. Compute partial dot products
 * 4. Accumulate results
 *
 * Performance improvement: ~10x faster than naive
 */
void matrixMultiplyTiled(const float* A, const float* B, float* C,
                         int m, int k, int n);

/**
 * Matrix transpose: B = A^T
 * A: (m x n), B: (n x m)
 *
 * Challenge: Memory coalescing
 * - Reading A is coalesced
 * - Writing B is not (unless we're careful)
 *
 * YOU NEED TO IMPLEMENT:
 * 1. 2D indexing
 * 2. Transpose logic: B[j][i] = A[i][j]
 * 3. (Advanced) Use shared memory for coalescing
 */
void matrixTranspose(const float* A, float* B, int m, int n);

/**
 * Matrix addition: C = A + B
 *
 * Simpler than multiply - element-wise operation
 */
void matrixAdd(const float* A, const float* B, float* C,
              int m, int n);

// Kernels
__global__ void matrixMultiplyKernel(const float* A, const float* B, float* C,
                                     int m, int k, int n);
__global__ void matrixMultiplyTiledKernel(const float* A, const float* B, float* C,
                                          int m, int k, int n);
__global__ void matrixTransposeKernel(const float* A, float* B, int m, int n);
__global__ void matrixAddKernel(const float* A, const float* B, float* C,
                               int m, int n);

} // namespace cuda
