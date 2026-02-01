#pragma once

#include "tensor.h"

namespace cnn {

/**
 * Base class for all neural network layers
 */
class Layer {
public:
    virtual ~Layer() = default;

    /**
     * Forward pass - compute output from input
     * @param input Input tensor
     * @return Output tensor
     */
    virtual Tensor forward(const Tensor& input) = 0;

    /**
     * Get output shape given input shape
     */
    virtual std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const = 0;
};

} // namespace cnn
