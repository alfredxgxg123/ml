#pragma once

#include <cuda_runtime.h>
#include <string>
#include <stdexcept>

namespace cuda {

/**
 * CUDA Error Checking
 *
 * YOU NEED TO IMPLEMENT:
 * - Error checking macros
 * - Device query functions
 * - Memory management helpers
 */

// Error checking macro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            throw std::runtime_error( \
                std::string("CUDA error: ") + cudaGetErrorString(err) + \
                " at " + __FILE__ + ":" + std::to_string(__LINE__)); \
        } \
    } while(0)

/**
 * Get GPU device properties
 */
struct DeviceInfo {
    std::string name;
    size_t total_memory;
    int compute_capability_major;
    int compute_capability_minor;
    int max_threads_per_block;
    int multiprocessor_count;
};

DeviceInfo get_device_info(int device = 0);

/**
 * Print device properties
 */
void print_device_info(int device = 0);

/**
 * Set GPU device
 */
void set_device(int device = 0);

/**
 * Synchronize device (wait for all kernels to complete)
 */
void synchronize();

} // namespace cuda
