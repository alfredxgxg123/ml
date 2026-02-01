#pragma once

#include "lstm_cell.h"
#include <vector>

namespace lstm {

/**
 * Multi-layer LSTM Network
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Process sequence through LSTM layers
 * - Handle multiple layers with cell and hidden states
 */
class LSTM {
public:
    /**
     * @param input_size Size of input
     * @param hidden_size Size of hidden state
     * @param num_layers Number of LSTM layers
     */
    LSTM(size_t input_size, size_t hidden_size, size_t num_layers = 1);

    /**
     * Forward pass through entire sequence
     * @param sequence Vector of input vectors
     * @return Vector of outputs (from last layer)
     */
    std::vector<std::vector<double>> forward(
        const std::vector<std::vector<double>>& sequence);

    const std::vector<LSTMCell::State>& get_states() const {
        return states_;
    }

    size_t input_size() const { return input_size_; }
    size_t hidden_size() const { return hidden_size_; }
    size_t num_layers() const { return num_layers_; }

private:
    size_t input_size_;
    size_t hidden_size_;
    size_t num_layers_;

    std::vector<LSTMCell> cells_;
    std::vector<LSTMCell::State> states_;
};

} // namespace lstm
