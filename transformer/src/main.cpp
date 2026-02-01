#include "transformer.h"
#include <iostream>

int main() {
    std::cout << "Transformer Demo - Attention Is All You Need\n";
    std::cout << "=============================================\n\n";

    // Create transformer: d_model=64, num_heads=4, num_layers=2, d_ff=256
    transformer::Transformer model(64, 4, 2, 256);

    std::cout << "Transformer Architecture:\n";
    std::cout << "  Model dimension (d_model): 64\n";
    std::cout << "  Number of heads: 4\n";
    std::cout << "  Number of layers: " << model.num_layers() << "\n";
    std::cout << "  Feed-forward dimension: 256\n\n";

    std::cout << "Key Components:\n";
    std::cout << "  1. Positional Encoding - Adds position information\n";
    std::cout << "  2. Multi-Head Attention - Attends to different positions\n";
    std::cout << "  3. Feed-Forward Network - Processes each position\n";
    std::cout << "  4. Residual Connections - Helps training deep networks\n";
    std::cout << "  5. Layer Normalization - Stabilizes training\n\n";

    std::cout << "Self-Attention Formula:\n";
    std::cout << "  Attention(Q, K, V) = softmax(QK^T / √d_k) V\n\n";

    std::cout << "Note: Currently all functions are skeletons.\n";
    std::cout << "Implement the TODO sections to see actual forward pass!\n";

    return 0;
}
