#include "lstm.h"

namespace lstm {

LSTM::LSTM(size_t input_size, size_t hidden_size, size_t num_layers)
    : input_size_(input_size),
      hidden_size_(hidden_size),
      num_layers_(num_layers) {

    // TODO: Create LSTM cells for each layer
    // First layer: input_size -> hidden_size
    // Other layers: hidden_size -> hidden_size
}

std::vector<std::vector<double>> LSTM::forward(
    const std::vector<std::vector<double>>& sequence) {

    // TODO: Implement LSTM forward pass
    //
    // Similar to RNN but with cell states:
    // 1. Initialize states (hidden and cell) for each layer
    // 2. For each timestep:
    //      current_input = sequence[t]
    //      For each layer l:
    //        states[l] = cells[l].forward(current_input, states[l])
    //        current_input = states[l].hidden
    //      outputs[t] = states[last_layer].hidden
    // 3. Return outputs
    //
    // Hints:
    // - Use LSTMCell::State which contains both hidden and cell
    // - Initialize states using cells[l].init_state()

    return {}; // PLACEHOLDER
}

} // namespace lstm
