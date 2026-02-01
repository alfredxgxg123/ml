#include "conv_layer.h"
#include <cmath>

namespace cnn {

ConvLayer::ConvLayer(size_t in_channels, size_t out_channels,
                     size_t kernel_size, size_t stride, size_t padding)
    : in_channels_(in_channels),
      out_channels_(out_channels),
      kernel_size_(kernel_size),
      stride_(stride),
      padding_(padding),
      weights_(out_channels, in_channels, kernel_size, kernel_size),
      bias_(out_channels) {

    // Initialize weights with small random values
    weights_.random(-0.1, 0.1);
    bias_.zeros();
}

Tensor ConvLayer::forward(const Tensor& input) {
    // TODO: Implement 2D convolution
    //
    // Steps:
    // 1. Get input dimensions
    // 2. Compute output dimensions
    // 3. Create output tensor
    // 4. For each output channel:
    //      For each output position (i, j):
    //        sum = 0
    //        For each input channel:
    //          For each kernel position (ki, kj):
    //            input_i = i * stride + ki - padding
    //            input_j = j * stride + kj - padding
    //            if valid position:
    //              sum += input[ic][input_i][input_j] * weights[oc][ic][ki][kj]
    //        output[oc][i][j] = sum + bias[oc]
    //
    // Hints:
    // - Use compute_output_size() to get output dimensions
    // - Check bounds when accessing input with padding
    // - Remember to add bias after convolution

    return Tensor(); // PLACEHOLDER
}

std::vector<size_t> ConvLayer::output_shape(const std::vector<size_t>& input_shape) const {
    // TODO: Compute output shape
    // Input: (C, H, W) or (B, C, H, W)
    // Output: (out_channels, out_H, out_W) or (B, out_channels, out_H, out_W)
    //
    // Hints:
    // - Use compute_output_size() for H and W dimensions
    // - Keep batch dimension if present

    return {}; // PLACEHOLDER
}

size_t ConvLayer::compute_output_size(size_t input_size) const {
    // TODO: Compute output size for one dimension
    // Formula: (input_size - kernel_size + 2*padding) / stride + 1
    //
    // Hints:
    // - Use integer division
    // - Make sure to handle padding correctly

    return 0; // PLACEHOLDER
}

} // namespace cnn
