#pragma once

#include "transformer_block.h"
#include "positional_encoding.h"
#include <vector>
#include <memory>

namespace transformer {

/**
 * Transformer Encoder
 *
 * Stack of transformer blocks with positional encoding
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Add positional encoding, pass through blocks
 */
class Transformer {
public:
    /**
     * @param d_model Model dimension
     * @param num_heads Number of attention heads
     * @param num_layers Number of transformer blocks
     * @param d_ff Feed-forward dimension
     */
    Transformer(size_t d_model, size_t num_heads,
                size_t num_layers, size_t d_ff);

    /**
     * Forward pass through transformer
     * @param input Input embeddings (seq_len x d_model)
     * @return Output (seq_len x d_model)
     *
     * Steps:
     * 1. Add positional encoding to input
     * 2. Pass through each transformer block
     */
    Matrix forward(const Matrix& input);

    size_t num_layers() const { return blocks_.size(); }

private:
    std::vector<std::unique_ptr<TransformerBlock>> blocks_;
};

} // namespace transformer
