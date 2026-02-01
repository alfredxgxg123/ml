#pragma once

#include <vector>
#include <utility>

namespace rl {

struct State {
    std::vector<double> features;

    State() = default;
    explicit State(const std::vector<double>& f) : features(f) {}

    bool operator==(const State& other) const {
        return features == other.features;
    }
};

struct StepResult {
    State next_state;
    double reward;
    bool done;
};

/**
 * Base class for reinforcement learning environments
 *
 * YOU NEED TO IMPLEMENT:
 * - reset(): Initialize environment to starting state
 * - step(): Execute action and return result
 * - get_action_space_size(): Return number of possible actions
 * - is_terminal(): Check if current state is terminal
 */
class Environment {
public:
    virtual ~Environment() = default;

    /**
     * Reset the environment to initial state
     * @return Initial state
     */
    virtual State reset() = 0;

    /**
     * Execute an action in the environment
     * @param action The action to take
     * @return StepResult containing next_state, reward, and done flag
     */
    virtual StepResult step(int action) = 0;

    /**
     * Get the number of possible actions
     * @return Number of actions in action space
     */
    virtual int get_action_space_size() const = 0;

    /**
     * Check if the given state is a terminal state
     * @param state The state to check
     * @return true if terminal, false otherwise
     */
    virtual bool is_terminal(const State& state) const = 0;

    /**
     * Get the current state
     * @return Current state
     */
    virtual State get_current_state() const = 0;
};

} // namespace rl
