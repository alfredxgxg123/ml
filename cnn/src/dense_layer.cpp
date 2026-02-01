#include "dense_layer.h"

namespace cnn {

DenseLayer::DenseLayer(size_t in_features, size_t out_features)
    : in_features_(in_features),
      out_features_(out_features),
      weights_(in_features, out_features),
      bias_(out_features) {

    weights_.random(-0.1, 0.1);
    bias_.zeros();
}

Tensor DenseLayer::forward(const Tensor& input) {
    // TODO: Implement fully connected layer
    // Output = Input * Weights + Bias
    //
    // Steps:
    // 1. Create output tensor (out_features)
    // 2. For each output feature j:
    //      sum = bias[j]
    //      For each input feature i:
    //        sum += input[i] * weights[i][j]
    //      output[j] = sum
    //
    // Hints:
    // - This is matrix-vector multiplication
    // - Don't forget to add bias

    return Tensor(); // PLACEHOLDER
}

std::vector<size_t> DenseLayer::output_shape(const std::vector<size_t>& input_shape) const {
    // TODO: Return output shape
    // Input: (in_features)
    // Output: (out_features)

    return {}; // PLACEHOLDER
}

} // namespace cnn
