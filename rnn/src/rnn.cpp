#include "rnn.h"

namespace rnn {

RNN::RNN(size_t input_size, size_t hidden_size, size_t num_layers)
    : input_size_(input_size),
      hidden_size_(hidden_size),
      num_layers_(num_layers) {

    // TODO: Create RNN cells for each layer
    // First layer: input_size -> hidden_size
    // Other layers: hidden_size -> hidden_size
    //
    // Hint: Use cells_.emplace_back() or push_back()
}

std::vector<std::vector<double>> RNN::forward(
    const std::vector<std::vector<double>>& sequence,
    std::vector<std::vector<double>> initial_hidden) {

    // TODO: Implement RNN forward pass
    //
    // Steps:
    // 1. Initialize hidden states (use initial_hidden or zeros)
    // 2. For each timestep in sequence:
    //      current_input = sequence[t]
    //      For each layer l:
    //        hidden_states[l] = cells[l].forward(current_input, hidden_states[l])
    //        current_input = hidden_states[l]  // Output of layer l is input to layer l+1
    //      outputs[t] = hidden_states[last_layer]
    // 3. Return outputs
    //
    // Hints:
    // - Initialize hidden_states_ to zeros if initial_hidden is empty
    // - Store outputs for each timestep
    // - Final output of last layer is the RNN output at each timestep

    return {}; // PLACEHOLDER
}

} // namespace rnn
