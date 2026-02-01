#pragma once

#include "layer.h"
#include "tensor.h"
#include <cmath>

namespace cnn {

enum class ActivationType {
    RELU,
    SIGMOID,
    TANH
};

/**
 * Activation Layer
 *
 * YOU NEED TO IMPLEMENT:
 * - ReLU: f(x) = max(0, x)
 * - Sigmoid: f(x) = 1 / (1 + exp(-x))
 * - Tanh: f(x) = tanh(x)
 */
class ActivationLayer : public Layer {
public:
    explicit ActivationLayer(ActivationType type) : type_(type) {}

    /**
     * Apply activation function element-wise
     */
    Tensor forward(const Tensor& input) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override {
        return input_shape; // Activation doesn't change shape
    }

    ActivationType type() const { return type_; }

private:
    double relu(double x) const;
    double sigmoid(double x) const;
    double tanh_fn(double x) const;

    ActivationType type_;
};

} // namespace cnn
