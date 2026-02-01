#include "q_learning_agent.h"
#include <algorithm>
#include <limits>

namespace rl {

int QLearningAgent::select_action(const State& state) {
    // TODO: Implement epsilon-greedy action selection
    // 1. With probability epsilon, select random action
    // 2. Otherwise, select action with highest Q-value
    //
    // Hints:
    // - Use std::uniform_real_distribution for random probability
    // - Use std::uniform_int_distribution for random action
    // - Use get_best_action() for greedy action
    // - Use rng_ as random number generator

    return 0; // PLACEHOLDER - IMPLEMENT ME!
}

void QLearningAgent::update(const State& state, int action, double reward,
                           const State& next_state, bool done) {
    // TODO: Implement Q-learning update rule
    // Q(s,a) = Q(s,a) + learning_rate * (reward + discount_factor * max_a'(Q(s',a')) - Q(s,a))
    //
    // If done is true, there's no next state, so:
    // Q(s,a) = Q(s,a) + learning_rate * (reward - Q(s,a))
    //
    // Hints:
    // - Get current Q-value using get_q_value()
    // - Get max next Q-value using get_max_q_value()
    // - Update q_table_[state.features][action]
    // - Initialize Q-values to 0 if state not in table

    // PLACEHOLDER - IMPLEMENT ME!
}

double QLearningAgent::get_q_value(const State& state, int action) const {
    // TODO: Return Q-value for state-action pair
    // Return 0.0 if state hasn't been seen before
    //
    // Hints:
    // - Use q_table_.find(state.features)
    // - Check if action index is valid

    return 0.0; // PLACEHOLDER - IMPLEMENT ME!
}

double QLearningAgent::get_max_q_value(const State& state) const {
    // TODO: Return maximum Q-value across all actions for this state
    // Return 0.0 if state hasn't been seen before
    //
    // Hints:
    // - Use std::max_element or iterate through all actions
    // - Handle case where state not in Q-table

    return 0.0; // PLACEHOLDER - IMPLEMENT ME!
}

int QLearningAgent::get_best_action(const State& state) const {
    // TODO: Return action with highest Q-value for this state
    // Return random action if state hasn't been seen before
    //
    // Hints:
    // - Iterate through all actions to find max Q-value
    // - Use std::max_element with appropriate iterator
    // - Handle ties by selecting first max

    return 0; // PLACEHOLDER - IMPLEMENT ME!
}

} // namespace rl
