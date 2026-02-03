#include "layer_trainable.h"

namespace cnn {

DenseLayerTrainable::DenseLayerTrainable(size_t in_features, size_t out_features)
    : in_features_(in_features), out_features_(out_features),
      weights_(Tensor(in_features, out_features)),
      bias_(Tensor(out_features)) {

    weights_.value.random(-0.1, 0.1);
    bias_.value.zeros();
}

Tensor DenseLayerTrainable::forward(const Tensor& input) {
    // Cache input for backward pass
    last_input_ = input;

    // TODO: Implement forward pass
    // output = input * weights + bias
    //
    // Same as before, but cache input!

    return Tensor(); // PLACEHOLDER
}

Tensor DenseLayerTrainable::backward(const Tensor& grad_output) {
    // TODO: Implement backward pass
    //
    // Compute three gradients:
    // 1. dL/dW = input^T * grad_output
    // 2. dL/db = sum(grad_output, axis=0)
    // 3. dL/dinput = grad_output * W^T
    //
    // Steps:
    // 1. Compute weight gradient:
    //    For each output neuron j:
    //      For each input feature i:
    //        dW[i][j] += input[i] * grad_output[j]
    //
    // 2. Compute bias gradient:
    //    For each output neuron j:
    //      db[j] += grad_output[j]
    //
    // 3. Compute input gradient (to pass backward):
    //    For each input feature i:
    //      grad_input[i] = sum over j: grad_output[j] * W[i][j]
    //
    // Hints:
    // - Use last_input_ (cached from forward)
    // - Accumulate into weights_.gradient and bias_.gradient (+=)
    // - Return grad_input for previous layer

    return Tensor(); // PLACEHOLDER
}

std::vector<size_t> DenseLayerTrainable::output_shape(
    const std::vector<size_t>& input_shape) const {
    return {out_features_};
}

// ReLU with backward pass

Tensor ReLUTrainable::forward(const Tensor& input) {
    // Cache input for backward
    last_input_ = input;

    // TODO: Apply ReLU
    // output[i] = max(0, input[i])

    return Tensor(); // PLACEHOLDER
}

Tensor ReLUTrainable::backward(const Tensor& grad_output) {
    // TODO: ReLU gradient
    //
    // Gradient passes through only where input > 0
    // grad_input[i] = grad_output[i] if input[i] > 0 else 0
    //
    // Steps:
    // 1. Create grad_input with same shape as grad_output
    // 2. For each element:
    //      if last_input_[i] > 0:
    //        grad_input[i] = grad_output[i]
    //      else:
    //        grad_input[i] = 0
    //
    // Hints:
    // - Use last_input_ to check if > 0
    // - Element-wise operation

    return Tensor(); // PLACEHOLDER
}

// Convolution backward (simplified stub)

ConvLayerTrainable::ConvLayerTrainable(size_t in_channels, size_t out_channels,
                                       size_t kernel_size, size_t stride, size_t padding)
    : in_channels_(in_channels), out_channels_(out_channels),
      kernel_size_(kernel_size), stride_(stride), padding_(padding),
      weights_(Tensor(out_channels, in_channels, kernel_size, kernel_size)),
      bias_(Tensor(out_channels)) {

    weights_.value.random(-0.1, 0.1);
    bias_.value.zeros();
}

Tensor ConvLayerTrainable::forward(const Tensor& input) {
    last_input_ = input;

    // TODO: Implement convolution forward
    // (Can reuse from previous ConvLayer implementation)

    return Tensor(); // PLACEHOLDER
}

Tensor ConvLayerTrainable::backward(const Tensor& grad_output) {
    // TODO: Implement convolution backward (ADVANCED!)
    //
    // This is the most complex backward pass.
    // Simplified approach:
    //
    // 1. Compute dL/dWeights:
    //    Correlate input with grad_output
    //
    // 2. Compute dL/dInput:
    //    Convolve grad_output with flipped weights
    //
    // Note: Full implementation is complex
    // Start with dense layer first, come back to this!
    //
    // For now, can return zero gradient (will prevent training conv layers)

    return Tensor(); // PLACEHOLDER - Advanced!
}

std::vector<size_t> ConvLayerTrainable::output_shape(
    const std::vector<size_t>& input_shape) const {
    // Same as before
    return {};
}

} // namespace cnn
