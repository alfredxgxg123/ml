#include "rnn_cell.h"

namespace rnn {

RNNCell::RNNCell(size_t input_size, size_t hidden_size)
    : input_size_(input_size),
      hidden_size_(hidden_size),
      weight_ih_(hidden_size, input_size),
      weight_hh_(hidden_size, hidden_size),
      bias_(hidden_size, 0.0) {

    weight_ih_.random();
    weight_hh_.random();
}

std::vector<double> RNNCell::forward(const std::vector<double>& input,
                                    const std::vector<double>& hidden_state) {
    // TODO: Implement RNN cell forward pass
    // Formula: h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)
    //
    // Steps:
    // 1. Compute W_ih * x_t (matrix-vector multiplication)
    // 2. Compute W_hh * h_{t-1} (matrix-vector multiplication)
    // 3. Add the two results and bias: sum = (1) + (2) + b
    // 4. Apply tanh activation to sum
    //
    // Hints:
    // - Use weight_ih_.multiply_vector(input)
    // - Use weight_hh_.multiply_vector(hidden_state)
    // - Use add_vectors() to add vectors
    // - Use tanh_vector() for activation

    return {}; // PLACEHOLDER
}

std::vector<double> RNNCell::init_hidden() const {
    // TODO: Return zero vector of size hidden_size
    return {}; // PLACEHOLDER
}

} // namespace rnn
