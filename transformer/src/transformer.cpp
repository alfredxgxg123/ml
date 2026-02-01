#include "transformer.h"

namespace transformer {

Transformer::Transformer(size_t d_model, size_t num_heads,
                         size_t num_layers, size_t d_ff) {
    // TODO: Create transformer blocks
    //
    // For each layer:
    //   blocks_.push_back(std::make_unique<TransformerBlock>(d_model, num_heads, d_ff))
}

Matrix Transformer::forward(const Matrix& input) {
    // TODO: Implement transformer forward pass
    //
    // Steps:
    // 1. Add positional encoding to input
    // 2. Pass through each transformer block sequentially
    //
    // Hints:
    // - Use PositionalEncoding::add_positional_encoding()
    // - Chain blocks: output of block i is input to block i+1

    return Matrix(); // PLACEHOLDER
}

} // namespace transformer
