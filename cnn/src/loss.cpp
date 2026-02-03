#include "loss.h"
#include <cmath>
#include <algorithm>

namespace cnn {

double CrossEntropyLoss::forward(const Tensor& predictions, const Tensor& targets) {
    // TODO: Implement cross entropy loss
    //
    // Formula: L = -sum(y * log(p + eps)) / batch_size
    //
    // Steps:
    // 1. For each example in batch:
    //      For each class:
    //        loss += target[class] * log(prediction[class] + 1e-10)
    // 2. Average over batch size
    // 3. Return negative loss
    //
    // Hints:
    // - predictions and targets have same shape (batch_size x num_classes)
    // - Add epsilon (1e-10) to prevent log(0)
    // - Use std::log()

    return 0.0; // PLACEHOLDER
}

Tensor CrossEntropyLoss::backward(const Tensor& predictions, const Tensor& targets) {
    // TODO: Implement gradient
    //
    // For softmax + cross-entropy, the gradient simplifies to:
    // dL/dp = (predictions - targets) / batch_size
    //
    // Steps:
    // 1. Create gradient tensor with same shape as predictions
    // 2. For each element: grad = (pred - target) / batch_size
    // 3. Return gradient tensor
    //
    // Hints:
    // - Element-wise subtraction
    // - Divide by batch_size (predictions.batch() or predictions.rows())

    return Tensor(); // PLACEHOLDER
}

double MSELoss::forward(const Tensor& predictions, const Tensor& targets) {
    // TODO: Implement MSE loss
    //
    // Formula: L = (1/n) * sum((predictions - targets)^2)
    //
    // Steps:
    // 1. Compute difference: diff = predictions - targets
    // 2. Square each element
    // 3. Sum all squared differences
    // 4. Divide by number of elements
    //
    // Hints:
    // - Iterate over all elements
    // - Use std::pow(diff, 2) or diff * diff

    return 0.0; // PLACEHOLDER
}

Tensor MSELoss::backward(const Tensor& predictions, const Tensor& targets) {
    // TODO: Implement MSE gradient
    //
    // Formula: dL/dp = (2/n) * (predictions - targets)
    //
    // Steps:
    // 1. Compute difference
    // 2. Multiply by 2/n
    //
    // Hints:
    // - n = total number of elements
    // - Element-wise operations

    return Tensor(); // PLACEHOLDER
}

} // namespace cnn
