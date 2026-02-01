#include "cnn.h"

namespace cnn {

void CNN::add_layer(std::unique_ptr<Layer> layer) {
    layers_.push_back(std::move(layer));
}

Tensor CNN::forward(const Tensor& input) {
    // TODO: Forward pass through all layers
    //
    // Steps:
    // 1. Start with input as current
    // 2. For each layer:
    //      current = layer->forward(current)
    // 3. Return final output
    //
    // Hints:
    // - Chain layer outputs: output of layer i is input to layer i+1

    return Tensor(); // PLACEHOLDER
}

} // namespace cnn
