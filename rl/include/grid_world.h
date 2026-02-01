#pragma once

#include "environment.h"
#include <vector>

namespace rl {

/**
 * Simple GridWorld environment for testing RL algorithms
 *
 * Grid layout (default 4x4):
 * S . . .
 * . # . .
 * . . . .
 * . . . G
 *
 * S = Start, G = Goal, # = Obstacle, . = Empty
 * Actions: 0=Up, 1=Down, 2=Left, 3=Right
 * Rewards: Goal=+10, Obstacle=-5, Step=-1
 *
 * YOU NEED TO IMPLEMENT:
 * - reset(): Set agent to start position
 * - step(): Move agent, handle boundaries/obstacles, return rewards
 * - is_terminal(): Check if agent reached goal
 * - position_to_state(): Convert (x,y) to State
 * - state_to_position(): Convert State to (x,y)
 */
class GridWorld : public Environment {
public:
    struct Position {
        int x, y;
        bool operator==(const Position& other) const {
            return x == other.x && y == other.y;
        }
    };

    /**
     * Constructor
     * @param width Grid width
     * @param height Grid height
     * @param start_pos Starting position
     * @param goal_pos Goal position
     * @param obstacles List of obstacle positions
     */
    GridWorld(int width = 4, int height = 4,
              Position start_pos = {0, 0},
              Position goal_pos = {3, 3},
              std::vector<Position> obstacles = {{1, 1}});

    State reset() override;
    StepResult step(int action) override;
    int get_action_space_size() const override;
    bool is_terminal(const State& state) const override;
    State get_current_state() const override;

    // Helper methods
    Position get_current_position() const { return current_pos_; }
    Position get_goal_position() const { return goal_pos_; }
    bool is_obstacle(const Position& pos) const;
    bool is_valid_position(const Position& pos) const;

private:
    /**
     * Convert position to state representation
     * State features: [x, y]
     */
    State position_to_state(const Position& pos) const;

    /**
     * Convert state to position
     */
    Position state_to_position(const State& state) const;

    int width_;
    int height_;
    Position start_pos_;
    Position goal_pos_;
    Position current_pos_;
    std::vector<Position> obstacles_;

    // Rewards
    static constexpr double GOAL_REWARD = 10.0;
    static constexpr double OBSTACLE_PENALTY = -5.0;
    static constexpr double STEP_COST = -1.0;
};

} // namespace rl
