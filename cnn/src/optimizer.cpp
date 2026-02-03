#include "optimizer.h"
#include <cmath>

namespace cnn {

void SGD::step(std::vector<Parameter*>& parameters) {
    // TODO: Implement SGD update
    //
    // For each parameter:
    //   value = value - learning_rate * gradient
    //
    // Steps:
    // 1. Iterate through all parameters
    // 2. For each element in parameter:
    //      param.value.data()[i] -= learning_rate * param.gradient.data()[i]
    //
    // Hints:
    // - Access data vectors directly for speed
    // - Update in-place

    // PLACEHOLDER
}

void SGDMomentum::step(std::vector<Parameter*>& parameters) {
    // TODO: Implement SGD with momentum
    //
    // For each parameter:
    //   velocity = momentum * velocity + gradient
    //   value = value - learning_rate * velocity
    //
    // Steps:
    // 1. Check if velocity exists for this parameter (first time?)
    // 2. If not, initialize velocity tensor with zeros
    // 3. Update velocity: v = momentum * v + grad
    // 4. Update parameter: param -= learning_rate * v
    //
    // Hints:
    // - Use velocities_ map to store velocity per parameter
    // - velocities_[param] creates entry if doesn't exist
    // - Initialize: Tensor(same_size_as_param); tensor.zeros();

    // PLACEHOLDER
}

void Adam::step(std::vector<Parameter*>& parameters) {
    // TODO: Implement Adam optimizer
    //
    // For each parameter:
    //   t += 1
    //   m = β1*m + (1-β1)*grad
    //   v = β2*v + (1-β2)*grad^2
    //   m_hat = m / (1 - β1^t)
    //   v_hat = v / (1 - β2^t)
    //   param -= α * m_hat / (sqrt(v_hat) + ε)
    //
    // Steps:
    // 1. Increment global timestep
    // 2. For each parameter:
    //      a. Initialize m, v if first time
    //      b. Update first moment: m = β1*m + (1-β1)*grad
    //      c. Update second moment: v = β2*v + (1-β2)*grad^2
    //      d. Bias correction: m_hat, v_hat
    //      e. Update parameter
    //
    // Hints:
    // - Use first_moments_ and second_moments_ maps
    // - std::pow(beta1, t_) for bias correction
    // - std::sqrt() for second moment
    // - Element-wise operations

    // PLACEHOLDER
}

} // namespace cnn
