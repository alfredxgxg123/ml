#pragma once

#include "tensor.h"
#include <vector>

namespace cnn {

/**
 * Loss Functions for Training
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): Compute loss value
 * - backward(): Compute gradient of loss w.r.t. predictions
 */

enum class LossType {
    CROSS_ENTROPY,
    MSE  // Mean Squared Error
};

class Loss {
public:
    virtual ~Loss() = default;

    /**
     * Compute loss
     * @param predictions Model predictions
     * @param targets Ground truth labels
     * @return Loss value (scalar)
     */
    virtual double forward(const Tensor& predictions, const Tensor& targets) = 0;

    /**
     * Compute gradient of loss w.r.t. predictions
     * @param predictions Model predictions
     * @param targets Ground truth labels
     * @return Gradient tensor (same shape as predictions)
     */
    virtual Tensor backward(const Tensor& predictions, const Tensor& targets) = 0;
};

/**
 * Cross Entropy Loss (for classification)
 *
 * Formula: L = -sum(y * log(p))
 * Where y = target (one-hot), p = prediction (softmax output)
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): -sum(targets * log(predictions))
 * - backward(): predictions - targets
 */
class CrossEntropyLoss : public Loss {
public:
    /**
     * Compute cross entropy loss
     * @param predictions Softmax probabilities (batch_size x num_classes)
     * @param targets One-hot encoded labels (batch_size x num_classes)
     * @return Average loss over batch
     *
     * Formula:
     * For each example: L_i = -sum(y_i * log(p_i + eps))
     * Total: L = mean(L_i)
     *
     * Hints:
     * - Add small epsilon (1e-10) to prevent log(0)
     * - Average over batch size
     */
    double forward(const Tensor& predictions, const Tensor& targets) override;

    /**
     * Compute gradient: dL/d(predictions)
     * @return Gradient (predictions - targets) / batch_size
     *
     * Note: This is simplified for softmax + cross-entropy
     * The gradient is just (predictions - targets)
     */
    Tensor backward(const Tensor& predictions, const Tensor& targets) override;
};

/**
 * Mean Squared Error Loss (for regression)
 *
 * Formula: L = mean((predictions - targets)^2)
 *
 * YOU NEED TO IMPLEMENT:
 * - forward(): mean of squared differences
 * - backward(): 2 * (predictions - targets) / n
 */
class MSELoss : public Loss {
public:
    /**
     * Compute MSE loss
     * Formula: L = (1/n) * sum((p - t)^2)
     */
    double forward(const Tensor& predictions, const Tensor& targets) override;

    /**
     * Compute gradient: dL/d(predictions)
     * Formula: dL/dp = (2/n) * (predictions - targets)
     */
    Tensor backward(const Tensor& predictions, const Tensor& targets) override;
};

} // namespace cnn
