#pragma once

#include "matrix.h"
#include "attention.h"
#include <vector>

namespace transformer {

/**
 * Multi-Head Attention
 *
 * Allows model to attend to different representation subspaces
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Split into heads, apply attention, concatenate
 */
class MultiHeadAttention {
public:
    /**
     * @param d_model Model dimension
     * @param num_heads Number of attention heads
     */
    MultiHeadAttention(size_t d_model, size_t num_heads);

    /**
     * Forward pass
     * @param Q Query (seq_len x d_model)
     * @param K Key (seq_len x d_model)
     * @param V Value (seq_len x d_model)
     * @return Output (seq_len x d_model)
     *
     * Steps:
     * 1. Linear projections: Q' = QW_q, K' = KW_k, V' = VW_v
     * 2. Split into num_heads: (seq_len x d_model) -> num_heads x (seq_len x d_k)
     * 3. Apply attention to each head
     * 4. Concatenate heads
     * 5. Final linear projection
     */
    Matrix forward(const Matrix& Q, const Matrix& K, const Matrix& V);

    size_t d_model() const { return d_model_; }
    size_t num_heads() const { return num_heads_; }
    size_t d_k() const { return d_k_; }

private:
    size_t d_model_;
    size_t num_heads_;
    size_t d_k_;  // d_model / num_heads

    Matrix W_q_;  // Query projection
    Matrix W_k_;  // Key projection
    Matrix W_v_;  // Value projection
    Matrix W_o_;  // Output projection
};

} // namespace transformer
