#pragma once

#include "environment.h"
#include <random>

namespace rl {

/**
 * Base class for reinforcement learning agents
 *
 * YOU NEED TO IMPLEMENT:
 * - select_action(): Choose action based on current state
 * - update(): Update agent's knowledge based on experience
 */
class Agent {
public:
    explicit Agent(int action_space_size, double learning_rate = 0.1,
                   double discount_factor = 0.99, double epsilon = 0.1)
        : action_space_size_(action_space_size),
          learning_rate_(learning_rate),
          discount_factor_(discount_factor),
          epsilon_(epsilon),
          rng_(std::random_device{}()) {}

    virtual ~Agent() = default;

    /**
     * Select an action based on the current state
     * Should implement epsilon-greedy strategy
     * @param state Current state
     * @return Selected action
     */
    virtual int select_action(const State& state) = 0;

    /**
     * Update the agent's policy/value function based on experience
     * @param state Current state
     * @param action Action taken
     * @param reward Reward received
     * @param next_state Next state
     * @param done Whether episode is done
     */
    virtual void update(const State& state, int action, double reward,
                       const State& next_state, bool done) = 0;

    /**
     * Set exploration rate (epsilon for epsilon-greedy)
     * @param epsilon New epsilon value
     */
    void set_epsilon(double epsilon) { epsilon_ = epsilon; }

    double get_epsilon() const { return epsilon_; }
    double get_learning_rate() const { return learning_rate_; }
    double get_discount_factor() const { return discount_factor_; }

protected:
    int action_space_size_;
    double learning_rate_;
    double discount_factor_;
    double epsilon_;
    std::mt19937 rng_;
};

} // namespace rl
