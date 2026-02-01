#include <gtest/gtest.h>
#include "agent.h"

using namespace rl;

// Concrete implementation for testing base class
class TestAgent : public Agent {
public:
    explicit TestAgent(int action_space_size)
        : Agent(action_space_size, 0.1, 0.99, 0.1) {}

    int select_action(const State& state) override {
        return 0; // Dummy implementation
    }

    void update(const State& state, int action, double reward,
               const State& next_state, bool done) override {
        // Dummy implementation
    }
};

TEST(AgentTest, InitializationWithDefaultParameters) {
    TestAgent agent(4);

    EXPECT_EQ(agent.get_learning_rate(), 0.1);
    EXPECT_EQ(agent.get_discount_factor(), 0.99);
    EXPECT_EQ(agent.get_epsilon(), 0.1);
}

TEST(AgentTest, InitializationWithCustomParameters) {
    Agent* agent = new TestAgent(4);
    delete agent;

    SUCCEED(); // Just checking construction/destruction works
}

TEST(AgentTest, SetEpsilonChangesExplorationRate) {
    TestAgent agent(4);

    agent.set_epsilon(0.5);
    EXPECT_EQ(agent.get_epsilon(), 0.5);

    agent.set_epsilon(0.0);
    EXPECT_EQ(agent.get_epsilon(), 0.0);
}
