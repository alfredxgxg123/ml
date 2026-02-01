#include "activation.h"
#include <algorithm>
#include <cmath>

namespace cnn {

Tensor ActivationLayer::forward(const Tensor& input) {
    // TODO: Apply activation function element-wise
    //
    // Steps:
    // 1. Create output tensor with same shape as input
    // 2. For each element in input:
    //      Apply activation function based on type_
    //      Store result in output
    //
    // Hints:
    // - Use relu(), sigmoid(), or tanh_fn() based on type_
    // - Iterate over all elements in input.data()

    return Tensor(); // PLACEHOLDER
}

double ActivationLayer::relu(double x) const {
    // TODO: Implement ReLU activation
    // ReLU(x) = max(0, x)
    //
    // Hints:
    // - Use std::max

    return 0.0; // PLACEHOLDER
}

double ActivationLayer::sigmoid(double x) const {
    // TODO: Implement Sigmoid activation
    // Sigmoid(x) = 1 / (1 + exp(-x))
    //
    // Hints:
    // - Use std::exp
    // - Handle numerical stability for large |x|

    return 0.0; // PLACEHOLDER
}

double ActivationLayer::tanh_fn(double x) const {
    // TODO: Implement Tanh activation
    // Tanh(x) = tanh(x)
    //
    // Hints:
    // - Use std::tanh

    return 0.0; // PLACEHOLDER
}

} // namespace cnn
