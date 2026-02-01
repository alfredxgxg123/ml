#include "lstm.h"
#include <iostream>

int main() {
    std::cout << "LSTM Demo - Long Short-Term Memory\n";
    std::cout << "===================================\n\n";

    lstm::LSTM network(3, 5, 2);

    std::cout << "LSTM Architecture:\n";
    std::cout << "  Input size: " << network.input_size() << "\n";
    std::cout << "  Hidden size: " << network.hidden_size() << "\n";
    std::cout << "  Num layers: " << network.num_layers() << "\n\n";

    std::cout << "LSTM Gates:\n";
    std::cout << "  - Forget gate: Controls what to forget from cell state\n";
    std::cout << "  - Input gate: Controls what new info to store\n";
    std::cout << "  - Output gate: Controls what to output\n";
    std::cout << "  - Cell state: Long-term memory\n\n";

    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3},
        {0.6, 0.7, 0.4}
    };

    std::cout << "Input sequence: " << sequence.size() << " timesteps\n\n";

    std::cout << "Note: Currently all functions are skeletons.\n";
    std::cout << "Implement the TODO sections to see actual forward pass!\n";

    return 0;
}
