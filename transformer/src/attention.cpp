#include "attention.h"
#include <cmath>

namespace transformer {

Matrix Attention::forward(const Matrix& Q, const Matrix& K, const Matrix& V) {
    // TODO: Implement scaled dot-product attention
    //
    // Steps:
    // 1. Compute scores = Q * K^T
    // 2. Scale by sqrt(d_k): scores / sqrt(d_k)
    // 3. Apply softmax to each row of scores
    // 4. Multiply by V: attention_output = softmax(scores) * V
    //
    // Hints:
    // - d_k = K.cols() (key dimension)
    // - Use K.transpose() for K^T
    // - Use scores.scale(1.0 / sqrt(d_k))
    // - Use scores.softmax()

    return Matrix(); // PLACEHOLDER
}

Matrix Attention::get_attention_weights(const Matrix& Q, const Matrix& K) {
    // TODO: Compute attention weights (without multiplying by V)
    //
    // Steps:
    // 1. scores = Q * K^T
    // 2. scale by sqrt(d_k)
    // 3. softmax
    //
    // This is useful for visualization

    return Matrix(); // PLACEHOLDER
}

} // namespace transformer
