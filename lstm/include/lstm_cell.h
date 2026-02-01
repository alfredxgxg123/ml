#pragma once

#include "matrix.h"
#include <vector>
#include <utility>

namespace lstm {

/**
 * LSTM Cell with forget, input, and output gates
 *
 * Formulas:
 * f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)  -- Forget gate
 * i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)  -- Input gate
 * g_t = tanh(W_g * [h_{t-1}, x_t] + b_g)     -- Cell candidate
 * o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)  -- Output gate
 * c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t            -- Cell state
 * h_t = o_t ⊙ tanh(c_t)                      -- Hidden state
 *
 * Where ⊙ is element-wise multiplication (Hadamard product)
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Compute all gates and update states
 * - Gate computations (forget, input, output)
 * - Cell state update
 * - Hidden state update
 */
class LSTMCell {
public:
    struct State {
        std::vector<double> hidden;  // h_t
        std::vector<double> cell;    // c_t
    };

    /**
     * @param input_size Size of input vector
     * @param hidden_size Size of hidden state
     */
    LSTMCell(size_t input_size, size_t hidden_size);

    /**
     * Forward pass through LSTM cell
     * @param input Input vector x_t
     * @param prev_state Previous state (h_{t-1}, c_{t-1})
     * @return New state (h_t, c_t)
     */
    State forward(const std::vector<double>& input, const State& prev_state);

    /**
     * Initialize state to zeros
     */
    State init_state() const;

    size_t input_size() const { return input_size_; }
    size_t hidden_size() const { return hidden_size_; }

private:
    std::vector<double> compute_gate(const Matrix& weight,
                                     const std::vector<double>& bias,
                                     const std::vector<double>& input,
                                     const std::vector<double>& hidden,
                                     bool use_sigmoid = true);

    size_t input_size_;
    size_t hidden_size_;

    // Forget gate
    Matrix weight_f_;
    std::vector<double> bias_f_;

    // Input gate
    Matrix weight_i_;
    std::vector<double> bias_i_;

    // Cell candidate
    Matrix weight_g_;
    std::vector<double> bias_g_;

    // Output gate
    Matrix weight_o_;
    std::vector<double> bias_o_;
};

} // namespace lstm
