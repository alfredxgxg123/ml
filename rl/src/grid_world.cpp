#include "grid_world.h"
#include <algorithm>

namespace rl {

GridWorld::GridWorld(int width, int height, Position start_pos,
                     Position goal_pos, std::vector<Position> obstacles)
    : width_(width), height_(height), start_pos_(start_pos),
      goal_pos_(goal_pos), current_pos_(start_pos), obstacles_(obstacles) {}

State GridWorld::reset() {
    // TODO: Reset the environment to initial state
    // Set current_pos_ to start_pos_ and return corresponding state
    //
    // Hints:
    // - Use position_to_state() to convert position to state

    return State(); // PLACEHOLDER - IMPLEMENT ME!
}

StepResult GridWorld::step(int action) {
    // TODO: Execute action and return result
    // Actions: 0=Up, 1=Down, 2=Left, 3=Right
    //
    // Logic:
    // 1. Calculate next position based on action
    // 2. Check if next position is valid (within bounds)
    // 3. Check if next position is obstacle
    // 4. Update current_pos_ if valid and not obstacle
    // 5. Calculate reward:
    //    - GOAL_REWARD if reached goal
    //    - OBSTACLE_PENALTY if hit obstacle
    //    - STEP_COST otherwise
    // 6. Check if episode is done (reached goal)
    // 7. Return StepResult
    //
    // Hints:
    // - Use is_valid_position() and is_obstacle()
    // - If invalid move, stay in place and give STEP_COST

    StepResult result;
    result.next_state = State();
    result.reward = 0.0;
    result.done = false;
    return result; // PLACEHOLDER - IMPLEMENT ME!
}

int GridWorld::get_action_space_size() const {
    return 4; // Up, Down, Left, Right
}

bool GridWorld::is_terminal(const State& state) const {
    // TODO: Check if state is terminal (reached goal)
    //
    // Hints:
    // - Convert state to position using state_to_position()
    // - Compare with goal_pos_

    return false; // PLACEHOLDER - IMPLEMENT ME!
}

State GridWorld::get_current_state() const {
    return position_to_state(current_pos_);
}

bool GridWorld::is_obstacle(const Position& pos) const {
    // TODO: Check if position contains an obstacle
    //
    // Hints:
    // - Use std::find on obstacles_ vector

    return false; // PLACEHOLDER - IMPLEMENT ME!
}

bool GridWorld::is_valid_position(const Position& pos) const {
    // TODO: Check if position is within grid bounds
    //
    // Hints:
    // - Check: 0 <= pos.x < width_ and 0 <= pos.y < height_

    return false; // PLACEHOLDER - IMPLEMENT ME!
}

State GridWorld::position_to_state(const Position& pos) const {
    // TODO: Convert position to state representation
    // State should have features = [x, y]
    //
    // Hints:
    // - Create State with vector {pos.x, pos.y}

    return State(); // PLACEHOLDER - IMPLEMENT ME!
}

GridWorld::Position GridWorld::state_to_position(const State& state) const {
    // TODO: Convert state to position
    //
    // Hints:
    // - Extract x and y from state.features
    // - state.features[0] is x, state.features[1] is y

    return Position{0, 0}; // PLACEHOLDER - IMPLEMENT ME!
}

} // namespace rl
