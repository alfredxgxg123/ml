#pragma once

#include "layer.h"
#include "tensor.h"

namespace cnn {

/**
 * 2D Convolutional Layer
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Perform 2D convolution
 * - compute output dimensions
 * - handle padding and stride
 *
 * Formula: output_size = (input_size - kernel_size + 2*padding) / stride + 1
 */
class ConvLayer : public Layer {
public:
    /**
     * @param in_channels Number of input channels
     * @param out_channels Number of output channels (filters)
     * @param kernel_size Size of convolution kernel (assumed square)
     * @param stride Stride of convolution
     * @param padding Padding to add to input
     */
    ConvLayer(size_t in_channels, size_t out_channels,
              size_t kernel_size, size_t stride = 1, size_t padding = 0);

    /**
     * Forward pass: perform 2D convolution
     * Input: (channels, height, width) or (batch, channels, height, width)
     * Output: (out_channels, out_height, out_width)
     *
     * Convolution operation:
     * For each output channel:
     *   For each input channel:
     *     Slide kernel over input
     *     Multiply and sum
     *   Add bias
     */
    Tensor forward(const Tensor& input) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override;

    // Accessors
    const Tensor& weights() const { return weights_; }
    const Tensor& bias() const { return bias_; }

    size_t in_channels() const { return in_channels_; }
    size_t out_channels() const { return out_channels_; }
    size_t kernel_size() const { return kernel_size_; }
    size_t stride() const { return stride_; }
    size_t padding() const { return padding_; }

private:
    size_t compute_output_size(size_t input_size) const;

    size_t in_channels_;
    size_t out_channels_;
    size_t kernel_size_;
    size_t stride_;
    size_t padding_;

    Tensor weights_;  // Shape: (out_channels, in_channels, kernel_size, kernel_size)
    Tensor bias_;     // Shape: (out_channels)
};

} // namespace cnn
