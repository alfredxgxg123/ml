#include <gtest/gtest.h>
#include "rnn_cell.h"

using namespace rnn;

TEST(RNNCellTest, Initialization) {
    RNNCell cell(3, 5);
    EXPECT_EQ(cell.input_size(), 3);
    EXPECT_EQ(cell.hidden_size(), 5);
}

TEST(RNNCellTest, InitHidden) {
    RNNCell cell(3, 5);
    auto hidden = cell.init_hidden();
    EXPECT_EQ(hidden.size(), 5);
    for (double val : hidden) {
        EXPECT_EQ(val, 0.0);
    }
}

TEST(RNNCellTest, ForwardPass) {
    RNNCell cell(3, 5);

    std::vector<double> input = {1.0, 0.5, 0.2};
    std::vector<double> hidden = cell.init_hidden();

    auto new_hidden = cell.forward(input, hidden);
    EXPECT_EQ(new_hidden.size(), 5);
}

TEST(RNNCellTest, ForwardPassRange) {
    RNNCell cell(3, 5);

    std::vector<double> input = {1.0, 0.5, 0.2};
    std::vector<double> hidden = cell.init_hidden();

    auto new_hidden = cell.forward(input, hidden);

    // Tanh output should be in [-1, 1]
    for (double val : new_hidden) {
        EXPECT_GE(val, -1.0);
        EXPECT_LE(val, 1.0);
    }
}
