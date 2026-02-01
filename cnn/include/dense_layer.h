#pragma once

#include "layer.h"
#include "tensor.h"

namespace cnn {

/**
 * Fully Connected (Dense) Layer
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Matrix multiplication + bias
 * - Output = Input * Weights + Bias
 */
class DenseLayer : public Layer {
public:
    /**
     * @param in_features Number of input features
     * @param out_features Number of output features
     */
    DenseLayer(size_t in_features, size_t out_features);

    /**
     * Forward pass: y = xW + b
     * Input: (in_features)
     * Output: (out_features)
     */
    Tensor forward(const Tensor& input) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override;

    const Tensor& weights() const { return weights_; }
    const Tensor& bias() const { return bias_; }

private:
    size_t in_features_;
    size_t out_features_;

    Tensor weights_;  // Shape: (in_features, out_features)
    Tensor bias_;     // Shape: (out_features)
};

} // namespace cnn
