#include "lstm_cell.h"

namespace lstm {

LSTMCell::LSTMCell(size_t input_size, size_t hidden_size)
    : input_size_(input_size),
      hidden_size_(hidden_size),
      weight_f_(hidden_size, input_size + hidden_size),
      bias_f_(hidden_size, 0.0),
      weight_i_(hidden_size, input_size + hidden_size),
      bias_i_(hidden_size, 0.0),
      weight_g_(hidden_size, input_size + hidden_size),
      bias_g_(hidden_size, 0.0),
      weight_o_(hidden_size, input_size + hidden_size),
      bias_o_(hidden_size, 0.0) {

    weight_f_.random();
    weight_i_.random();
    weight_g_.random();
    weight_o_.random();
}

LSTMCell::State LSTMCell::forward(const std::vector<double>& input,
                                  const State& prev_state) {
    // TODO: Implement LSTM forward pass
    //
    // Steps:
    // 1. Compute forget gate: f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
    // 2. Compute input gate: i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
    // 3. Compute cell candidate: g_t = tanh(W_g * [h_{t-1}, x_t] + b_g)
    // 4. Compute output gate: o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)
    // 5. Update cell state: c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
    // 6. Update hidden state: h_t = o_t ⊙ tanh(c_t)
    //
    // Hints:
    // - Use compute_gate() helper function
    // - Use hadamard_product() for element-wise multiplication (⊙)
    // - Use add_vectors() to add vectors
    // - Use tanh_vector() for activation

    State new_state;
    return new_state; // PLACEHOLDER
}

LSTMCell::State LSTMCell::init_state() const {
    // TODO: Return zero state
    State state;
    state.hidden = std::vector<double>(hidden_size_, 0.0);
    state.cell = std::vector<double>(hidden_size_, 0.0);
    return state;
}

std::vector<double> LSTMCell::compute_gate(const Matrix& weight,
                                          const std::vector<double>& bias,
                                          const std::vector<double>& input,
                                          const std::vector<double>& hidden,
                                          bool use_sigmoid) {
    // TODO: Compute gate activation
    //
    // Steps:
    // 1. Concatenate [h_{t-1}, x_t]
    // 2. Multiply by weight matrix
    // 3. Add bias
    // 4. Apply activation (sigmoid or tanh based on use_sigmoid)
    //
    // Hints:
    // - Create concatenated vector: [hidden..., input...]
    // - Use weight.multiply_vector()
    // - Use sigmoid_vector() or tanh_vector()

    return {}; // PLACEHOLDER
}

} // namespace lstm
