#pragma once

#include "layer.h"
#include "tensor.h"

namespace cnn {

enum class PoolingType {
    MAX,
    AVERAGE
};

/**
 * 2D Pooling Layer (Max or Average pooling)
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Perform max pooling or average pooling
 * - Slide pooling window over input
 * - Compute max or average in each window
 */
class PoolingLayer : public Layer {
public:
    /**
     * @param pool_size Size of pooling window (assumed square)
     * @param stride Stride of pooling
     * @param type Type of pooling (MAX or AVERAGE)
     */
    PoolingLayer(size_t pool_size, size_t stride,
                 PoolingType type = PoolingType::MAX);

    /**
     * Forward pass: perform pooling
     * Input: (channels, height, width)
     * Output: (channels, out_height, out_width)
     *
     * For each channel independently:
     *   Slide pooling window
     *   Compute max or average in window
     */
    Tensor forward(const Tensor& input) override;

    std::vector<size_t> output_shape(const std::vector<size_t>& input_shape) const override;

    size_t pool_size() const { return pool_size_; }
    size_t stride() const { return stride_; }
    PoolingType type() const { return type_; }

private:
    size_t compute_output_size(size_t input_size) const;

    size_t pool_size_;
    size_t stride_;
    PoolingType type_;
};

} // namespace cnn
