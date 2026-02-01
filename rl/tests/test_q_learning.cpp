#include <gtest/gtest.h>
#include "q_learning_agent.h"
#include <cmath>
#include <set>

using namespace rl;

class QLearningTest : public ::testing::Test {
protected:
    void SetUp() override {
        agent = std::make_unique<QLearningAgent>(4, 0.5, 0.9, 0.0);
    }

    std::unique_ptr<QLearningAgent> agent;
};

TEST_F(QLearningTest, InitialQValuesAreZero) {
    State state({0.0, 0.0});

    for (int action = 0; action < 4; ++action) {
        EXPECT_EQ(agent->get_q_value(state, action), 0.0);
    }
}

TEST_F(QLearningTest, GetMaxQValueOfUnseenStateIsZero) {
    State state({5.0, 5.0});
    EXPECT_EQ(agent->get_max_q_value(state), 0.0);
}

TEST_F(QLearningTest, UpdateIncreasesQValueForPositiveReward) {
    State state({0.0, 0.0});
    State next_state({1.0, 0.0});
    int action = 0;
    double reward = 10.0;

    double q_before = agent->get_q_value(state, action);
    agent->update(state, action, reward, next_state, true);
    double q_after = agent->get_q_value(state, action);

    EXPECT_GT(q_after, q_before);
}

TEST_F(QLearningTest, UpdateDecreasesQValueForNegativeReward) {
    State state({0.0, 0.0});
    State next_state({1.0, 0.0});
    int action = 0;
    double reward = -5.0;

    double q_before = agent->get_q_value(state, action);
    agent->update(state, action, reward, next_state, true);
    double q_after = agent->get_q_value(state, action);

    EXPECT_LT(q_after, q_before);
}

TEST_F(QLearningTest, QLearningUpdateFormulaCorrect) {
    // Set up a simple case where we can calculate expected Q-value
    State state({0.0, 0.0});
    State next_state({1.0, 0.0});
    int action = 0;
    double reward = 10.0;
    double lr = 0.5;
    double gamma = 0.9;

    // Initial Q-value is 0
    // For terminal state (done=true): Q(s,a) = Q(s,a) + lr * (reward - Q(s,a))
    // Q_new = 0 + 0.5 * (10 - 0) = 5.0

    agent->update(state, action, reward, next_state, true);
    double q_value = agent->get_q_value(state, action);

    EXPECT_NEAR(q_value, 5.0, 0.001);
}

TEST_F(QLearningTest, QLearningUpdateWithNextStateQValue) {
    // First, set up next_state to have a known max Q-value
    State state({0.0, 0.0});
    State next_state({1.0, 0.0});

    // Give next_state some Q-values
    agent->update(next_state, 0, 8.0, State({2.0, 0.0}), true);

    double max_next_q = agent->get_max_q_value(next_state);

    // Now update state
    double reward = 2.0;
    double lr = 0.5;
    double gamma = 0.9;

    agent->update(state, 0, reward, next_state, false);

    // Expected: Q(s,a) = 0 + 0.5 * (2 + 0.9 * max_next_q - 0)
    double expected = 0.5 * (reward + gamma * max_next_q);
    double actual = agent->get_q_value(state, 0);

    EXPECT_NEAR(actual, expected, 0.001);
}

TEST_F(QLearningTest, GetBestActionReturnsActionWithHighestQ) {
    State state({0.0, 0.0});

    // Set different Q-values
    agent->update(state, 0, 1.0, State({0.0, 0.0}), true);
    agent->update(state, 1, 5.0, State({0.0, 0.0}), true);
    agent->update(state, 2, 3.0, State({0.0, 0.0}), true);
    agent->update(state, 3, 2.0, State({0.0, 0.0}), true);

    int best_action = agent->get_best_action(state);
    EXPECT_EQ(best_action, 1); // Action 1 has highest Q-value
}

TEST_F(QLearningTest, SelectActionWithZeroEpsilonIsGreedy) {
    agent->set_epsilon(0.0); // Greedy

    State state({0.0, 0.0});

    // Set Q-values so action 2 is best
    agent->update(state, 0, 1.0, State({0.0, 0.0}), true);
    agent->update(state, 1, 2.0, State({0.0, 0.0}), true);
    agent->update(state, 2, 10.0, State({0.0, 0.0}), true);
    agent->update(state, 3, 1.0, State({0.0, 0.0}), true);

    // With epsilon=0, should always pick action 2
    for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(agent->select_action(state), 2);
    }
}

TEST_F(QLearningTest, SelectActionWithHighEpsilonExplores) {
    agent->set_epsilon(1.0); // Always explore

    State state({0.0, 0.0});

    // Set Q-values so action 2 is best
    agent->update(state, 0, 1.0, State({0.0, 0.0}), true);
    agent->update(state, 1, 2.0, State({0.0, 0.0}), true);
    agent->update(state, 2, 10.0, State({0.0, 0.0}), true);
    agent->update(state, 3, 1.0, State({0.0, 0.0}), true);

    // With epsilon=1.0, should explore (not always pick action 2)
    std::set<int> actions_taken;
    for (int i = 0; i < 100; ++i) {
        actions_taken.insert(agent->select_action(state));
    }

    // Should have taken multiple different actions
    EXPECT_GT(actions_taken.size(), 1);
}

TEST_F(QLearningTest, MultipleUpdatesConvergeQValues) {
    State state({0.0, 0.0});
    State next_state({1.0, 0.0});
    double reward = 10.0;
    int action = 0;

    // Multiple updates with same experience
    for (int i = 0; i < 20; ++i) {
        agent->update(state, action, reward, next_state, true);
    }

    // Q-value should converge close to reward (for terminal state)
    double q_value = agent->get_q_value(state, action);
    EXPECT_NEAR(q_value, reward, 1.0);
}

TEST_F(QLearningTest, DifferentStatesHaveIndependentQValues) {
    State state1({0.0, 0.0});
    State state2({1.0, 1.0});
    int action = 0;

    agent->update(state1, action, 10.0, State({0.0, 0.0}), true);
    agent->update(state2, action, -5.0, State({1.0, 1.0}), true);

    EXPECT_GT(agent->get_q_value(state1, action), 0.0);
    EXPECT_LT(agent->get_q_value(state2, action), 0.0);
}
