#pragma once

#include "matrix.h"

namespace transformer {

/**
 * Scaled Dot-Product Attention
 *
 * Formula: Attention(Q, K, V) = softmax(QK^T / √d_k) V
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Compute attention output
 * - Steps: Q*K^T -> scale -> softmax -> multiply by V
 */
class Attention {
public:
    /**
     * Compute scaled dot-product attention
     * @param Q Query matrix (seq_len x d_k)
     * @param K Key matrix (seq_len x d_k)
     * @param V Value matrix (seq_len x d_v)
     * @return Output matrix (seq_len x d_v)
     *
     * Steps:
     * 1. Compute scores = Q * K^T
     * 2. Scale by sqrt(d_k): scores / sqrt(d_k)
     * 3. Apply softmax to each row
     * 4. Multiply by V: attention_weights * V
     */
    static Matrix forward(const Matrix& Q, const Matrix& K, const Matrix& V);

    /**
     * Get attention weights (for visualization)
     * @param Q Query matrix
     * @param K Key matrix
     * @return Attention weights (seq_len x seq_len)
     */
    static Matrix get_attention_weights(const Matrix& Q, const Matrix& K);
};

} // namespace transformer
