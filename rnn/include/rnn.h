#pragma once

#include "rnn_cell.h"
#include <vector>

namespace rnn {

/**
 * Multi-layer Recurrent Neural Network
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Process sequence through RNN
 * - Handle multiple layers
 * - Return outputs and final hidden states
 */
class RNN {
public:
    /**
     * @param input_size Size of input
     * @param hidden_size Size of hidden state
     * @param num_layers Number of RNN layers
     */
    RNN(size_t input_size, size_t hidden_size, size_t num_layers = 1);

    /**
     * Forward pass through entire sequence
     * @param sequence Vector of input vectors (time_steps x input_size)
     * @param initial_hidden Initial hidden states (optional)
     * @return Vector of outputs (time_steps x hidden_size)
     *
     * For each timestep:
     *   For each layer:
     *     h_t = RNNCell(x_t, h_{t-1})
     */
    std::vector<std::vector<double>> forward(
        const std::vector<std::vector<double>>& sequence,
        std::vector<std::vector<double>> initial_hidden = {});

    /**
     * Get final hidden states
     */
    const std::vector<std::vector<double>>& get_hidden_states() const {
        return hidden_states_;
    }

    size_t input_size() const { return input_size_; }
    size_t hidden_size() const { return hidden_size_; }
    size_t num_layers() const { return num_layers_; }

private:
    size_t input_size_;
    size_t hidden_size_;
    size_t num_layers_;

    std::vector<RNNCell> cells_;  // One cell per layer
    std::vector<std::vector<double>> hidden_states_;  // Current hidden states
};

} // namespace rnn
