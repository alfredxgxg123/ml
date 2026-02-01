#include "rnn.h"
#include <iostream>
#include <iomanip>

int main() {
    std::cout << "RNN Demo - Recurrent Neural Network\n";
    std::cout << "====================================\n\n";

    // Create RNN: input_size=3, hidden_size=5, num_layers=2
    rnn::RNN network(3, 5, 2);

    std::cout << "RNN Architecture:\n";
    std::cout << "  Input size: " << network.input_size() << "\n";
    std::cout << "  Hidden size: " << network.hidden_size() << "\n";
    std::cout << "  Num layers: " << network.num_layers() << "\n\n";

    // Create sample sequence (5 timesteps, 3 features each)
    std::vector<std::vector<double>> sequence = {
        {1.0, 0.5, 0.2},
        {0.8, 0.6, 0.3},
        {0.6, 0.7, 0.4},
        {0.4, 0.8, 0.5},
        {0.2, 0.9, 0.6}
    };

    std::cout << "Input sequence: " << sequence.size() << " timesteps\n\n";

    std::cout << "Note: Currently all functions are skeletons.\n";
    std::cout << "Implement the TODO sections to see actual forward pass!\n";

    return 0;
}
