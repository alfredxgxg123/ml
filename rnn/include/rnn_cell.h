#pragma once

#include "matrix.h"
#include <vector>

namespace rnn {

/**
 * Basic RNN Cell
 *
 * Formula: h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Compute next hidden state
 * - Weight initialization
 */
class RNNCell {
public:
    /**
     * @param input_size Size of input vector
     * @param hidden_size Size of hidden state
     */
    RNNCell(size_t input_size, size_t hidden_size);

    /**
     * Forward pass through RNN cell
     * @param input Input vector at time t
     * @param hidden_state Previous hidden state h_{t-1}
     * @return New hidden state h_t
     *
     * Formula: h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)
     */
    std::vector<double> forward(const std::vector<double>& input,
                               const std::vector<double>& hidden_state);

    /**
     * Initialize hidden state to zeros
     */
    std::vector<double> init_hidden() const;

    size_t input_size() const { return input_size_; }
    size_t hidden_size() const { return hidden_size_; }

    const Matrix& weight_ih() const { return weight_ih_; }
    const Matrix& weight_hh() const { return weight_hh_; }
    const std::vector<double>& bias() const { return bias_; }

private:
    size_t input_size_;
    size_t hidden_size_;

    Matrix weight_ih_;  // Input to hidden (hidden_size x input_size)
    Matrix weight_hh_;  // Hidden to hidden (hidden_size x hidden_size)
    std::vector<double> bias_;  // Bias (hidden_size)
};

} // namespace rnn
