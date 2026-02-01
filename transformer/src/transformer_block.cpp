#include "transformer_block.h"

namespace transformer {

TransformerBlock::TransformerBlock(size_t d_model, size_t num_heads, size_t d_ff)
    : attention_(d_model, num_heads),
      feed_forward_(d_model, d_ff) {}

Matrix TransformerBlock::forward(const Matrix& input) {
    // TODO: Implement transformer block
    //
    // Steps:
    // 1. Self-attention with residual connection:
    //    attn_output = attention.forward(input, input, input)
    //    x = layer_norm(input + attn_output)
    //
    // 2. Feed-forward with residual connection:
    //    ff_output = feed_forward.forward(x)
    //    output = layer_norm(x + ff_output)
    //
    // Hints:
    // - Self-attention: Q, K, V are all the input
    // - Use layer_norm() function
    // - Residual connections: add input to output before norm

    return Matrix(); // PLACEHOLDER
}

} // namespace transformer
