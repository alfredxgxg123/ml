#pragma once

#include "multi_head_attention.h"
#include "feed_forward.h"

namespace transformer {

/**
 * Transformer Encoder Block
 *
 * Architecture:
 * Input -> MultiHeadAttention -> Add & Norm -> FeedForward -> Add & Norm -> Output
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Apply attention and feed-forward with residual connections
 */
class TransformerBlock {
public:
    /**
     * @param d_model Model dimension
     * @param num_heads Number of attention heads
     * @param d_ff Feed-forward hidden dimension
     */
    TransformerBlock(size_t d_model, size_t num_heads, size_t d_ff);

    /**
     * Forward pass through transformer block
     * @param input Input (seq_len x d_model)
     * @return Output (seq_len x d_model)
     *
     * Steps:
     * 1. x = input
     * 2. attn_output = multi_head_attention(x, x, x)
     * 3. x = layer_norm(x + attn_output)  // Residual connection
     * 4. ff_output = feed_forward(x)
     * 5. output = layer_norm(x + ff_output)  // Residual connection
     */
    Matrix forward(const Matrix& input);

private:
    MultiHeadAttention attention_;
    FeedForward feed_forward_;
};

} // namespace transformer
