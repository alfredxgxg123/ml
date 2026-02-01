#include "pooling_layer.h"
#include <algorithm>
#include <limits>

namespace cnn {

PoolingLayer::PoolingLayer(size_t pool_size, size_t stride, PoolingType type)
    : pool_size_(pool_size), stride_(stride), type_(type) {}

Tensor PoolingLayer::forward(const Tensor& input) {
    // TODO: Implement pooling
    //
    // Steps:
    // 1. Get input dimensions (C, H, W)
    // 2. Compute output dimensions
    // 3. Create output tensor
    // 4. For each channel independently:
    //      For each output position (i, j):
    //        Initialize pool_value (max: -inf, avg: 0)
    //        For each pooling window position (pi, pj):
    //          input_i = i * stride + pi
    //          input_j = j * stride + pj
    //          if valid position:
    //            if MAX: pool_value = max(pool_value, input[c][input_i][input_j])
    //            if AVG: pool_value += input[c][input_i][input_j]
    //        if AVG: pool_value /= (pool_size * pool_size)
    //        output[c][i][j] = pool_value
    //
    // Hints:
    // - Use std::max for max pooling
    // - Count valid positions for average pooling
    // - Use std::numeric_limits<double>::lowest() for max init

    return Tensor(); // PLACEHOLDER
}

std::vector<size_t> PoolingLayer::output_shape(const std::vector<size_t>& input_shape) const {
    // TODO: Compute output shape
    // Input: (C, H, W)
    // Output: (C, out_H, out_W)
    //
    // Hints:
    // - Channels stay the same
    // - Use compute_output_size() for spatial dimensions

    return {}; // PLACEHOLDER
}

size_t PoolingLayer::compute_output_size(size_t input_size) const {
    // TODO: Compute output size for one dimension
    // Formula: (input_size - pool_size) / stride + 1
    //
    // Hints:
    // - Use integer division

    return 0; // PLACEHOLDER
}

} // namespace cnn
