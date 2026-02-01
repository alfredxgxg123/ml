#include <gtest/gtest.h>
#include "grid_world.h"
#include "q_learning_agent.h"

using namespace rl;

class GridWorldIntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        env = std::make_unique<GridWorld>(4, 4,
                                         GridWorld::Position{0, 0},
                                         GridWorld::Position{3, 3},
                                         std::vector<GridWorld::Position>{{1, 1}});
        agent = std::make_unique<QLearningAgent>(4, 0.1, 0.99, 0.1);
    }

    std::unique_ptr<GridWorld> env;
    std::unique_ptr<QLearningAgent> agent;
};

TEST_F(GridWorldIntegrationTest, CompleteEpisodeReachesGoal) {
    State state = env->reset();
    bool reached_goal = false;
    int max_steps = 100;

    // Manually navigate to goal (right, right, right, down, down, down)
    const std::vector<int> path = {3, 3, 3, 1, 1, 1}; // Right x3, Down x3

    for (int action : path) {
        StepResult result = env->step(action);
        state = result.next_state;

        if (result.done) {
            reached_goal = true;
            break;
        }
    }

    EXPECT_TRUE(reached_goal);
    EXPECT_EQ(state.features[0], 3.0);
    EXPECT_EQ(state.features[1], 3.0);
}

TEST_F(GridWorldIntegrationTest, AgentCanLearnFromExperience) {
    // Run a short training loop
    const int num_episodes = 50;
    const int max_steps = 50;

    for (int episode = 0; episode < num_episodes; ++episode) {
        State state = env->reset();

        for (int step = 0; step < max_steps; ++step) {
            int action = agent->select_action(state);
            StepResult result = env->step(action);

            agent->update(state, action, result.reward,
                         result.next_state, result.done);

            state = result.next_state;

            if (result.done) {
                break;
            }
        }
    }

    // After training, Q-table should have entries
    const auto& q_table = agent->get_q_table();
    EXPECT_GT(q_table.size(), 0);
}

TEST_F(GridWorldIntegrationTest, AgentLearnsGoalHasHighValue) {
    // Train agent
    const int num_episodes = 100;
    const int max_steps = 50;

    for (int episode = 0; episode < num_episodes; ++episode) {
        State state = env->reset();

        for (int step = 0; step < max_steps; ++step) {
            int action = agent->select_action(state);
            StepResult result = env->step(action);

            agent->update(state, action, result.reward,
                         result.next_state, result.done);

            state = result.next_state;

            if (result.done) {
                break;
            }
        }
    }

    // State near goal should have higher Q-values than start
    State start_state({0.0, 0.0});
    State near_goal_state({3.0, 2.0});

    double start_max_q = agent->get_max_q_value(start_state);
    double near_goal_max_q = agent->get_max_q_value(near_goal_state);

    EXPECT_GT(near_goal_max_q, start_max_q);
}

TEST_F(GridWorldIntegrationTest, TrainingImprovesPerformance) {
    agent->set_epsilon(0.1);

    // Measure performance before training (random)
    QLearningAgent random_agent(4, 0.1, 0.99, 1.0); // epsilon=1.0 (random)
    int random_steps = 0;
    State state = env->reset();
    for (int step = 0; step < 100; ++step) {
        int action = random_agent.select_action(state);
        StepResult result = env->step(action);
        if (result.done) {
            random_steps = step + 1;
            break;
        }
        state = result.next_state;
    }

    // Train agent
    for (int episode = 0; episode < 200; ++episode) {
        state = env->reset();
        for (int step = 0; step < 50; ++step) {
            int action = agent->select_action(state);
            StepResult result = env->step(action);
            agent->update(state, action, result.reward,
                         result.next_state, result.done);
            state = result.next_state;
            if (result.done) break;
        }
    }

    // Test trained agent (greedy)
    agent->set_epsilon(0.0);
    state = env->reset();
    int trained_steps = 0;
    for (int step = 0; step < 100; ++step) {
        int action = agent->select_action(state);
        StepResult result = env->step(action);
        state = result.next_state;
        if (result.done) {
            trained_steps = step + 1;
            break;
        }
    }

    // Trained agent should perform better (fewer steps) than random
    // This test might be flaky due to randomness, but should generally pass
    EXPECT_LT(trained_steps, random_steps);
}
