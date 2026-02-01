#pragma once

#include "matrix.h"

namespace transformer {

/**
 * Position-wise Feed-Forward Network
 *
 * FFN(x) = ReLU(xW_1 + b_1)W_2 + b_2
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Two linear transformations with ReLU
 */
class FeedForward {
public:
    /**
     * @param d_model Model dimension
     * @param d_ff Hidden dimension (typically 4 * d_model)
     */
    FeedForward(size_t d_model, size_t d_ff);

    /**
     * Forward pass
     * @param input (seq_len x d_model)
     * @return output (seq_len x d_model)
     *
     * Steps:
     * 1. First linear: hidden = input * W1 + b1
     * 2. ReLU activation
     * 3. Second linear: output = hidden * W2 + b2
     */
    Matrix forward(const Matrix& input);

private:
    Matrix relu(const Matrix& input) const;

    size_t d_model_;
    size_t d_ff_;

    Matrix W1_;
    Matrix b1_;
    Matrix W2_;
    Matrix b2_;
};

} // namespace transformer
