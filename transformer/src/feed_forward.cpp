#include "feed_forward.h"
#include <algorithm>

namespace transformer {

FeedForward::FeedForward(size_t d_model, size_t d_ff)
    : d_model_(d_model),
      d_ff_(d_ff),
      W1_(d_model, d_ff),
      b1_(1, d_ff),
      W2_(d_ff, d_model),
      b2_(1, d_model) {

    W1_.random();
    W2_.random();
    b1_.zeros();
    b2_.zeros();
}

Matrix FeedForward::forward(const Matrix& input) {
    // TODO: Implement feed-forward network
    //
    // Steps:
    // 1. First linear transformation: hidden = input * W1
    // 2. Add bias: hidden = hidden + b1 (broadcast to all rows)
    // 3. Apply ReLU: hidden = relu(hidden)
    // 4. Second linear transformation: output = hidden * W2
    // 5. Add bias: output = output + b2
    //
    // Hints:
    // - Use input.multiply(W1_)
    // - For bias addition, add b1 to each row
    // - Use relu() helper function

    return Matrix(); // PLACEHOLDER
}

Matrix FeedForward::relu(const Matrix& input) const {
    // TODO: Apply ReLU activation element-wise
    // ReLU(x) = max(0, x)
    //
    // Hints:
    // - Create result matrix with same dimensions
    // - Apply std::max(0.0, x) to each element

    return Matrix(); // PLACEHOLDER
}

} // namespace transformer
