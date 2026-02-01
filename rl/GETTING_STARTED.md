# Getting Started with RL Project

## Quick Start

### Option 1: Using Make (Simple, no external dependencies for demo)

```bash
# Build the demo
make demo

# Run the demo (will show 0 rewards until you implement the logic)
./bin/rl_demo

# Clean build artifacts
make clean
```

### Option 2: Using CMake (Recommended for tests)

CMake will automatically download Google Test for you.

```bash
# Install CMake first (if not installed)
# macOS:
brew install cmake

# Ubuntu/Debian:
# sudo apt-get install cmake

# Build everything including tests
mkdir build
cd build
cmake ..
make

# Run tests (they will fail - this is expected!)
./rl_tests

# Run demo
./rl_demo
```

## Your TDD Journey

### Step 1: Run the Tests

```bash
cd build
./rl_tests
```

You should see many test failures. **This is good!** You're following TDD.

### Step 2: Pick a Function to Implement

Start with the simplest functions. I recommend this order:

1. **GridWorld::position_to_state()** in `src/grid_world.cpp`
2. **GridWorld::state_to_position()** in `src/grid_world.cpp`
3. **GridWorld::is_valid_position()** in `src/grid_world.cpp`
4. **GridWorld::is_obstacle()** in `src/grid_world.cpp`
5. **GridWorld::reset()** in `src/grid_world.cpp`
6. **GridWorld::is_terminal()** in `src/grid_world.cpp`
7. **GridWorld::step()** in `src/grid_world.cpp`

Then move to Q-Learning:

8. **QLearningAgent::get_q_value()** in `src/q_learning_agent.cpp`
9. **QLearningAgent::get_max_q_value()** in `src/q_learning_agent.cpp`
10. **QLearningAgent::get_best_action()** in `src/q_learning_agent.cpp`
11. **QLearningAgent::select_action()** in `src/q_learning_agent.cpp`
12. **QLearningAgent::update()** in `src/q_learning_agent.cpp`

### Step 3: Implement One Function

Open the file (e.g., `src/grid_world.cpp`) and find the TODO comment. Read the hints and implement the logic.

### Step 4: Rebuild and Test

```bash
# In build directory
make
./rl_tests
```

Watch the tests change from Red (failing) to Green (passing)!

### Step 5: Repeat

Continue with the next function.

## Understanding the Tests

### Test Files

- **test_environment.cpp** - Tests GridWorld mechanics (movement, rewards, terminal states)
- **test_q_learning.cpp** - Tests Q-learning algorithm (Q-values, updates, action selection)
- **test_agent.cpp** - Tests base agent functionality
- **test_grid_world.cpp** - Integration tests (agent + environment together)

### Running Specific Tests

```bash
# Run all tests
./rl_tests

# Run only environment tests
./rl_tests --gtest_filter=EnvironmentTest.*

# Run only Q-learning tests
./rl_tests --gtest_filter=QLearningTest.*

# Run a specific test
./rl_tests --gtest_filter=EnvironmentTest.ResetReturnsStartState
```

## Example: Implementing position_to_state()

Here's an example of implementing one function:

```cpp
// In src/grid_world.cpp
State GridWorld::position_to_state(const Position& pos) const {
    // State should have features = [x, y]
    return State({static_cast<double>(pos.x), static_cast<double>(pos.y)});
}
```

After implementing this, rebuild and run tests:
```bash
make
./rl_tests --gtest_filter=*PositionToState*
```

## Tips

1. **Read the header files** (`.h`) first - they explain what each function should do
2. **Read the test files** - they show exactly what behavior is expected
3. **Implement one function at a time** - don't try to do everything at once
4. **Use the TODO comments** - they have helpful hints
5. **Run tests frequently** - see your progress!
6. **Don't optimize early** - focus on making tests pass first

## When You're Done

Once all tests pass, your Q-learning agent will actually learn! Run the demo:

```bash
./rl_demo
```

You should see:
- Decreasing number of steps per episode
- Increasing total rewards
- The agent learning to navigate to the goal efficiently

## What You'll Learn

By implementing these functions, you'll understand:
- How RL environments work (states, actions, rewards)
- How Q-learning updates Q-values
- Epsilon-greedy exploration vs exploitation
- How agents learn optimal policies

Good luck! 🎯
