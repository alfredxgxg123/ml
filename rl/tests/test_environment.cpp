#include <gtest/gtest.h>
#include "grid_world.h"

using namespace rl;

class EnvironmentTest : public ::testing::Test {
protected:
    void SetUp() override {
        env = std::make_unique<GridWorld>(4, 4,
                                         GridWorld::Position{0, 0},
                                         GridWorld::Position{3, 3},
                                         std::vector<GridWorld::Position>{{1, 1}});
    }

    std::unique_ptr<GridWorld> env;
};

TEST_F(EnvironmentTest, ResetReturnsStartState) {
    State state = env->reset();
    ASSERT_EQ(state.features.size(), 2);
    EXPECT_EQ(state.features[0], 0.0);
    EXPECT_EQ(state.features[1], 0.0);
}

TEST_F(EnvironmentTest, ActionSpaceSizeIs4) {
    EXPECT_EQ(env->get_action_space_size(), 4);
}

TEST_F(EnvironmentTest, InitialStateNotTerminal) {
    env->reset();
    State initial_state = env->get_current_state();
    EXPECT_FALSE(env->is_terminal(initial_state));
}

TEST_F(EnvironmentTest, GoalStateIsTerminal) {
    env->reset();
    State goal_state({3.0, 3.0});
    EXPECT_TRUE(env->is_terminal(goal_state));
}

TEST_F(EnvironmentTest, ValidPositionChecks) {
    EXPECT_TRUE(env->is_valid_position({0, 0}));
    EXPECT_TRUE(env->is_valid_position({3, 3}));
    EXPECT_FALSE(env->is_valid_position({-1, 0}));
    EXPECT_FALSE(env->is_valid_position({0, -1}));
    EXPECT_FALSE(env->is_valid_position({4, 0}));
    EXPECT_FALSE(env->is_valid_position({0, 4}));
}

TEST_F(EnvironmentTest, ObstacleDetection) {
    EXPECT_TRUE(env->is_obstacle({1, 1}));
    EXPECT_FALSE(env->is_obstacle({0, 0}));
    EXPECT_FALSE(env->is_obstacle({3, 3}));
}

TEST_F(EnvironmentTest, MoveRightFromStart) {
    env->reset();
    // Action 3 = Right
    StepResult result = env->step(3);

    ASSERT_EQ(result.next_state.features.size(), 2);
    EXPECT_EQ(result.next_state.features[0], 1.0);
    EXPECT_EQ(result.next_state.features[1], 0.0);
    EXPECT_FALSE(result.done);
}

TEST_F(EnvironmentTest, MoveDownFromStart) {
    env->reset();
    // Action 1 = Down
    StepResult result = env->step(1);

    ASSERT_EQ(result.next_state.features.size(), 2);
    EXPECT_EQ(result.next_state.features[0], 0.0);
    EXPECT_EQ(result.next_state.features[1], 1.0);
    EXPECT_FALSE(result.done);
}

TEST_F(EnvironmentTest, MoveIntoWallStaysInPlace) {
    env->reset();
    // Action 0 = Up (should hit wall)
    StepResult result = env->step(0);

    ASSERT_EQ(result.next_state.features.size(), 2);
    EXPECT_EQ(result.next_state.features[0], 0.0);
    EXPECT_EQ(result.next_state.features[1], 0.0);
}

TEST_F(EnvironmentTest, ReachingGoalGivesPositiveReward) {
    env->reset();
    // Move to position (3,2) first
    env->step(3); // right to (1,0)
    env->step(3); // right to (2,0)
    env->step(3); // right to (3,0)
    env->step(1); // down to (3,1)
    env->step(1); // down to (3,2)

    // Now move to goal
    StepResult result = env->step(1); // down to (3,3)

    EXPECT_GT(result.reward, 0.0);
    EXPECT_TRUE(result.done);
}

TEST_F(EnvironmentTest, HittingObstacleGivesNegativeReward) {
    env->reset();
    // Move to (1,0) then try to move down to obstacle at (1,1)
    env->step(3); // right to (1,0)
    StepResult result = env->step(1); // down to (1,1) - obstacle!

    EXPECT_LT(result.reward, -1.0); // Should be obstacle penalty
}

TEST_F(EnvironmentTest, NormalStepHasSmallNegativeReward) {
    env->reset();
    StepResult result = env->step(3); // right to (1,0)

    EXPECT_LT(result.reward, 0.0);
    EXPECT_GT(result.reward, -2.0); // Step cost, not obstacle
}
