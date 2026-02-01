#include <gtest/gtest.h>
#include "lstm_cell.h"

using namespace lstm;

TEST(LSTMCellTest, Initialization) {
    LSTMCell cell(3, 5);
    EXPECT_EQ(cell.input_size(), 3);
    EXPECT_EQ(cell.hidden_size(), 5);
}

TEST(LSTMCellTest, InitState) {
    LSTMCell cell(3, 5);
    auto state = cell.init_state();

    EXPECT_EQ(state.hidden.size(), 5);
    EXPECT_EQ(state.cell.size(), 5);

    for (double val : state.hidden) {
        EXPECT_EQ(val, 0.0);
    }
    for (double val : state.cell) {
        EXPECT_EQ(val, 0.0);
    }
}

TEST(LSTMCellTest, ForwardPass) {
    LSTMCell cell(3, 5);

    std::vector<double> input = {1.0, 0.5, 0.2};
    auto prev_state = cell.init_state();

    auto new_state = cell.forward(input, prev_state);

    EXPECT_EQ(new_state.hidden.size(), 5);
    EXPECT_EQ(new_state.cell.size(), 5);
}

TEST(LSTMCellTest, OutputRange) {
    LSTMCell cell(3, 5);

    std::vector<double> input = {1.0, 0.5, 0.2};
    auto state = cell.init_state();

    auto new_state = cell.forward(input, state);

    // Hidden state (tanh output) should be in [-1, 1]
    for (double val : new_state.hidden) {
        EXPECT_GE(val, -1.0);
        EXPECT_LE(val, 1.0);
    }
}

TEST(LSTMCellTest, CellStateMemory) {
    LSTMCell cell(3, 5);

    std::vector<double> input = {1.0, 0.0, 0.0};
    auto state = cell.init_state();

    // Multiple forward passes
    state = cell.forward(input, state);
    auto cell_state_1 = state.cell;

    state = cell.forward(input, state);
    auto cell_state_2 = state.cell;

    // Cell states should be different (updated)
    bool different = false;
    for (size_t i = 0; i < cell_state_1.size(); ++i) {
        if (std::abs(cell_state_1[i] - cell_state_2[i]) > 0.001) {
            different = true;
            break;
        }
    }
    EXPECT_TRUE(different);
}
