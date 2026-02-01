# Reinforcement Learning (Q-Learning) Project

A TDD project for learning reinforcement learning fundamentals through Q-learning implementation.

## What You'll Implement

### Core Components

1. **Environment** (`src/grid_world.cpp`) - GridWorld environment
   - State representation
   - Action execution
   - Reward calculation
   - Terminal state detection

2. **Agent** (`src/q_learning_agent.cpp`) - Q-learning agent
   - Q-table (state-action value function)
   - Epsilon-greedy action selection
   - Q-learning update rule
   - Value function estimation

## Key Concepts

### Q-Learning Formula
```
Q(s,a) = Q(s,a) + α * (r + γ * max(Q(s',a')) - Q(s,a))

Where:
- Q(s,a): Q-value for state s, action a
- α (alpha): Learning rate
- r: Reward received
- γ (gamma): Discount factor
- s': Next state
- max(Q(s',a')): Maximum Q-value for next state
```

### Epsilon-Greedy Policy
```
With probability ε: Take random action (explore)
With probability 1-ε: Take best action (exploit)
```

### GridWorld Environment
```
Grid (4x4):
S . . .
. # . .
. . . .
. . . G

S = Start (0,0)
G = Goal (3,3)
# = Obstacle (1,1)
. = Empty cell

Actions: 0=Up, 1=Down, 2=Left, 3=Right
Rewards: Goal=+10, Obstacle=-5, Step=-1
```

## Build & Test

```bash
cd rl

# Using CMake
mkdir build && cd build
cmake ..
make
./rl_tests

# Or using Make
make demo
./bin/rl_demo
```

## Implementation Order

### GridWorld (7 functions):
1. `position_to_state()` - Convert (x,y) to State
2. `state_to_position()` - Convert State to (x,y)
3. `is_valid_position()` - Check grid bounds
4. `is_obstacle()` - Check for obstacles
5. `reset()` - Initialize environment
6. `is_terminal()` - Check if goal reached
7. `step()` - Execute action and return result

### Q-Learning Agent (5 functions):
1. `get_q_value()` - Retrieve Q-value for state-action
2. `get_max_q_value()` - Get max Q-value for state
3. `get_best_action()` - Greedy action selection
4. `select_action()` - Epsilon-greedy selection
5. `update()` - Q-learning update rule

## Key RL Concepts

### Value Functions
- **State Value V(s)**: Expected return from state s
- **Action Value Q(s,a)**: Expected return from state s taking action a

### Exploration vs Exploitation
- **Exploration**: Try new actions to discover better strategies
- **Exploitation**: Use known best actions to maximize reward

### Temporal Difference Learning
- Learn from experience without model of environment
- Update estimates based on other estimates (bootstrapping)

## Applications

- Game playing (Chess, Go, Atari)
- Robotics control
- Resource allocation
- Autonomous vehicles
- Trading strategies

## Differences from Supervised Learning

| Supervised Learning | Reinforcement Learning |
|-------------------|----------------------|
| Given labeled data | Agent explores environment |
| One-shot feedback | Sequential decisions |
| Immediate loss | Delayed rewards |
| Fixed dataset | Generated experience |

Good luck! 🎯
