#pragma once

#include "layer.h"
#include "tensor.h"
#include "optimizer.h"
#include <vector>

namespace cnn {

/**
 * Trainable Layer - extends Layer with backpropagation
 *
 * YOU NEED TO IMPLEMENT:
 * - backward(): Compute gradients
 * - get_parameters(): Return trainable parameters
 */
class TrainableLayer : public Layer {
public:
    virtual ~TrainableLayer() = default;

    /**
     * Backward pass - compute gradients
     * @param grad_output Gradient from next layer (∂L/∂output)
     * @return Gradient to pass to previous layer (∂L/∂input)
     *
     * Must also compute:
     * - ∂L/∂weights
     * - ∂L/∂bias
     */
    virtual Tensor backward(const Tensor& grad_output) = 0;

    /**
     * Get trainable parameters (weights, biases)
     */
    virtual std::vector<Parameter*> get_parameters() = 0;

    /**
     * Zero gradients before backward pass
     */
    virtual void zero_grad() {
        auto params = get_parameters();
        for (auto* param : params) {
            param->zero_grad();
        }
    }

protected:
    Tensor last_input_;  // Cache input for backward pass
};

/**
 * Trainable Dense Layer with Backpropagation
 *
 * Forward: y = xW + b
 * Backward:
 *   ∂L/∂W = x^T * grad_output
 *   ∂L/∂b = sum(grad_output, axis=0)
 *   ∂L/∂x = grad_output * W^T
 *
 * YOU NEED TO IMPLEMENT:
 * - backward(): Compute all three gradients
 */
class DenseLayerTrainable : public TrainableLayer {
public:
    DenseLayerTrainable(size_t in_features, size_t out_features);

    Tensor forward(const Tensor& input) override;

    /**
     * Backward pass through dense layer
     *
     * Given grad_output (∂L/∂output):
     * 1. Compute ∂L/∂weights = input^T * grad_output
     * 2. Compute ∂L/∂bias = sum(grad_output) over batch
     * 3. Compute ∂L/∂input = grad_output * weights^T
     *
     * Hints:
     * - Use last_input_ cached in forward()
     * - Matrix multiply for gradient computation
     * - Accumulate gradients (+=, not =)
     */
    Tensor backward(const Tensor& grad_output) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override;

    std::vector<Parameter*> get_parameters() override {
        return {&weights_, &bias_};
    }

private:
    size_t in_features_;
    size_t out_features_;

    Parameter weights_;  // (in_features, out_features)
    Parameter bias_;     // (out_features)
};

/**
 * Trainable Conv Layer with Backpropagation
 *
 * Forward: Convolution operation
 * Backward:
 *   ∂L/∂weights = convolve(input, grad_output)
 *   ∂L/∂input = convolve(grad_output, flipped_weights)
 *
 * YOU NEED TO IMPLEMENT:
 * - backward(): Gradient computation for convolution
 */
class ConvLayerTrainable : public TrainableLayer {
public:
    ConvLayerTrainable(size_t in_channels, size_t out_channels,
                       size_t kernel_size, size_t stride = 1, size_t padding = 0);

    Tensor forward(const Tensor& input) override;

    /**
     * Backward pass through conv layer
     *
     * This is complex! Steps:
     * 1. Compute ∂L/∂weights: correlate input with grad_output
     * 2. Compute ∂L/∂input: convolve grad_output with flipped weights
     *
     * Simplified version:
     * - Just compute approximate gradients
     * - Focus on understanding gradient flow
     *
     * Hints:
     * - This is the hardest backward pass!
     * - Can start with dense layer first
     * - Full implementation requires convolution/correlation operations
     */
    Tensor backward(const Tensor& grad_output) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override;

    std::vector<Parameter*> get_parameters() override {
        return {&weights_, &bias_};
    }

private:
    size_t in_channels_;
    size_t out_channels_;
    size_t kernel_size_;
    size_t stride_;
    size_t padding_;

    Parameter weights_;  // (out_channels, in_channels, kernel_size, kernel_size)
    Parameter bias_;     // (out_channels)
};

/**
 * Activation layers with backward pass
 */
class ReLUTrainable : public TrainableLayer {
public:
    Tensor forward(const Tensor& input) override;

    /**
     * ReLU backward
     * ∂L/∂input = grad_output * (input > 0)
     *
     * Gradient passes through only where input > 0
     */
    Tensor backward(const Tensor& grad_output) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override {
        return input_shape;
    }

    std::vector<Parameter*> get_parameters() override {
        return {};  // No trainable parameters
    }
};

} // namespace cnn
