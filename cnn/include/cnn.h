#pragma once

#include "layer.h"
#include "conv_layer.h"
#include "pooling_layer.h"
#include "activation.h"
#include "dense_layer.h"
#include <memory>
#include <vector>

namespace cnn {

/**
 * Simple CNN for image classification
 *
 * Architecture:
 * Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> Flatten -> Dense -> Softmax
 */
class CNN {
public:
    CNN() = default;

    /**
     * Add a layer to the network
     */
    void add_layer(std::unique_ptr<Layer> layer);

    /**
     * Forward pass through all layers
     */
    Tensor forward(const Tensor& input);

    /**
     * Get number of layers
     */
    size_t num_layers() const { return layers_.size(); }

private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

} // namespace cnn
