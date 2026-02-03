#pragma once

#include "tensor.h"
#include <vector>
#include <unordered_map>

namespace cnn {

/**
 * Parameter - wraps tensor with gradient
 */
struct Parameter {
    Tensor value;      // Parameter values (weights, biases)
    Tensor gradient;   // Accumulated gradients

    Parameter() = default;
    explicit Parameter(const Tensor& val) : value(val), gradient(val) {
        gradient.zeros();
    }

    void zero_grad() {
        gradient.zeros();
    }
};

/**
 * Base Optimizer Class
 *
 * YOU NEED TO IMPLEMENT:
 * - step(): Update parameters using gradients
 */
class Optimizer {
public:
    virtual ~Optimizer() = default;

    /**
     * Update parameters based on gradients
     * @param parameters List of parameters to update
     */
    virtual void step(std::vector<Parameter*>& parameters) = 0;

    /**
     * Zero out all gradients
     */
    void zero_grad(std::vector<Parameter*>& parameters) {
        for (auto* param : parameters) {
            param->zero_grad();
        }
    }

protected:
    double learning_rate_;
};

/**
 * Stochastic Gradient Descent (SGD)
 *
 * Update rule: θ = θ - α * ∇θ
 *
 * YOU NEED TO IMPLEMENT:
 * - step(): param = param - learning_rate * gradient
 */
class SGD : public Optimizer {
public:
    explicit SGD(double learning_rate = 0.01) {
        learning_rate_ = learning_rate;
    }

    /**
     * Update parameters using SGD
     *
     * For each parameter:
     *   value = value - learning_rate * gradient
     *
     * Hints:
     * - Iterate through all parameters
     * - Update in-place: param->value.data()[i] -= lr * param->gradient.data()[i]
     */
    void step(std::vector<Parameter*>& parameters) override;
};

/**
 * SGD with Momentum
 *
 * Update rule:
 *   v = β * v + ∇θ
 *   θ = θ - α * v
 *
 * YOU NEED TO IMPLEMENT:
 * - step(): Update with momentum
 * - Maintain velocity for each parameter
 */
class SGDMomentum : public Optimizer {
public:
    SGDMomentum(double learning_rate = 0.01, double momentum = 0.9)
        : momentum_(momentum) {
        learning_rate_ = learning_rate;
    }

    /**
     * Update with momentum
     *
     * For each parameter:
     *   velocity = momentum * velocity + gradient
     *   value = value - learning_rate * velocity
     *
     * Hints:
     * - Store velocity for each parameter (use map with pointer as key)
     * - Initialize velocity to zeros on first use
     */
    void step(std::vector<Parameter*>& parameters) override;

private:
    double momentum_;
    std::unordered_map<Parameter*, Tensor> velocities_;
};

/**
 * Adam Optimizer (Adaptive Moment Estimation)
 *
 * Update rules:
 *   m = β1 * m + (1-β1) * ∇θ           (first moment)
 *   v = β2 * v + (1-β2) * ∇θ^2         (second moment)
 *   m_hat = m / (1 - β1^t)             (bias correction)
 *   v_hat = v / (1 - β2^t)             (bias correction)
 *   θ = θ - α * m_hat / (sqrt(v_hat) + ε)
 *
 * YOU NEED TO IMPLEMENT:
 * - step(): Adam update with momentum and adaptive learning rate
 * - Track first and second moments
 * - Apply bias correction
 */
class Adam : public Optimizer {
public:
    Adam(double learning_rate = 0.001, double beta1 = 0.9,
         double beta2 = 0.999, double epsilon = 1e-8)
        : beta1_(beta1), beta2_(beta2), epsilon_(epsilon), t_(0) {
        learning_rate_ = learning_rate;
    }

    /**
     * Adam update
     *
     * Steps:
     * 1. Increment timestep t
     * 2. Update first moment: m = β1*m + (1-β1)*grad
     * 3. Update second moment: v = β2*v + (1-β2)*grad^2
     * 4. Bias correction: m_hat = m/(1-β1^t), v_hat = v/(1-β2^t)
     * 5. Update: param -= lr * m_hat / (sqrt(v_hat) + eps)
     *
     * Hints:
     * - Store m and v for each parameter
     * - Element-wise operations
     * - Use std::pow for bias correction
     */
    void step(std::vector<Parameter*>& parameters) override;

private:
    double beta1_;
    double beta2_;
    double epsilon_;
    size_t t_;  // Timestep

    std::unordered_map<Parameter*, Tensor> first_moments_;   // m
    std::unordered_map<Parameter*, Tensor> second_moments_;  // v
};

} // namespace cnn
