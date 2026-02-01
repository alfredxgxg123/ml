#pragma once

#include "agent.h"
#include <map>
#include <vector>

namespace rl {

/**
 * Q-Learning Agent implementation
 *
 * YOU NEED TO IMPLEMENT:
 * - select_action(): Epsilon-greedy action selection
 * - update(): Q-learning update rule: Q(s,a) = Q(s,a) + lr * (r + gamma * max(Q(s',a')) - Q(s,a))
 * - get_q_value(): Return Q-value for state-action pair
 * - get_max_q_value(): Return maximum Q-value for a state
 */
class QLearningAgent : public Agent {
public:
    explicit QLearningAgent(int action_space_size, double learning_rate = 0.1,
                           double discount_factor = 0.99, double epsilon = 0.1)
        : Agent(action_space_size, learning_rate, discount_factor, epsilon) {}

    /**
     * Select action using epsilon-greedy policy
     * With probability epsilon: random action
     * Otherwise: action with highest Q-value
     */
    int select_action(const State& state) override;

    /**
     * Update Q-values using Q-learning update rule
     * Q(s,a) = Q(s,a) + alpha * (reward + gamma * max_a'(Q(s',a')) - Q(s,a))
     */
    void update(const State& state, int action, double reward,
               const State& next_state, bool done) override;

    /**
     * Get Q-value for a state-action pair
     * @param state The state
     * @param action The action
     * @return Q-value (0 if not seen before)
     */
    double get_q_value(const State& state, int action) const;

    /**
     * Get the maximum Q-value for a given state
     * @param state The state
     * @return Maximum Q-value across all actions
     */
    double get_max_q_value(const State& state) const;

    /**
     * Get the best action for a given state (greedy)
     * @param state The state
     * @return Action with highest Q-value
     */
    int get_best_action(const State& state) const;

    /**
     * Get the Q-table (for debugging/visualization)
     * @return Reference to Q-table
     */
    const std::map<std::vector<double>, std::vector<double>>& get_q_table() const {
        return q_table_;
    }

private:
    // Q-table: maps state features to vector of Q-values (one per action)
    std::map<std::vector<double>, std::vector<double>> q_table_;
};

} // namespace rl
