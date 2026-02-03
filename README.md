# Machine Learning Architectures - TDD Learning Projects

A collection of C++ projects for learning fundamental ML architectures through Test-Driven Development.

## Project Structure

```
ml/
├── README.md              # This file
├── COMPARISON.md          # Detailed comparison of all architectures
│
├── rl/                    # Reinforcement Learning (Q-Learning)
│   ├── include/           # Headers (environment.h, agent.h, etc.)
│   ├── src/               # Implementations with TODOs
│   ├── tests/             # 34 unit tests
│   └── README.md
│
├── cnn/                   # Convolutional Neural Network
│   ├── include/           # Headers (tensor.h, conv_layer.h, etc.)
│   ├── src/               # Implementations with TODOs
│   ├── tests/             # Unit tests for CNN layers
│   └── README.md
│
├── rnn/                   # Recurrent Neural Network
│   ├── include/           # Headers (matrix.h, rnn_cell.h, etc.)
│   ├── src/               # Implementations with TODOs
│   ├── tests/             # RNN tests
│   └── README.md
│
├── lstm/                  # Long Short-Term Memory
│   ├── include/           # Headers (lstm_cell.h with gates)
│   ├── src/               # Implementations with TODOs
│   ├── tests/             # LSTM tests
│   └── README.md
│
└── transformer/           # Transformer (Attention)
    ├── include/           # Headers (attention.h, etc.)
    ├── src/               # Implementations with TODOs
    ├── tests/             # Transformer tests
    └── README.md
```

## Quick Overview

### Foundational Projects

| Project | What It Does | Key Innovation | When to Use |
|---------|--------------|----------------|-------------|
| **RL** | Learn through trial & error | Q-learning algorithm | Games, robotics, decisions |
| **CNN** | Understand images | Convolution filters | Computer vision, images |
| **RNN** | Process sequences | Hidden state memory | Short sequences, time series |
| **LSTM** | Long-term memory | Forget/input/output gates | Long sequences, text |
| **Transformer** | Global attention | Self-attention mechanism | Modern NLP, any sequences |

### Advanced Projects (See [ADVANCED_PROJECTS.md](ADVANCED_PROJECTS.md))

| Project | What It Does | Difficulty | Used In |
|---------|--------------|------------|---------|
| **CUDA** | GPU Programming | Hard | PyTorch, TensorFlow |
| **PPO** | Policy Optimization | Medium | ChatGPT RLHF |
| **RLHF** | Learn from Human Feedback | Hard | ChatGPT, Claude |
| **DPO** | Direct Preference Learning | Medium | Zephyr, LLaMA 2 |
| **RLAIF** | AI Feedback (not human) | Medium | Constitutional AI |

## 🚀 Quick Start

**New here? Read these guides:**

1. **[GETTING_STARTED.md](GETTING_STARTED.md)** ⭐ - Complete guide for foundational projects
2. **[COMPARISON.md](COMPARISON.md)** - Understand differences between architectures
3. **[ADVANCED_PROJECTS.md](ADVANCED_PROJECTS.md)** 🚀 - CUDA, PPO, RLHF, DPO (ChatGPT techniques!)

**Or jump right in:**
```bash
# Start with foundations
cd rl && mkdir build && cd build && cmake .. && make && ./rl_tests

# Or advanced (if you've completed foundations)
cd ppo && mkdir build && cd build && cmake .. && make && ./ppo_tests
```

## What's Different?

### Reinforcement Learning vs Others

**RL is fundamentally different** - it's not about neural network architecture:

- **CNN/RNN/LSTM/Transformer**: Process data → predict output (supervised learning)
  - Need labeled training data
  - Learn patterns from examples
  - One-shot predictions

- **Reinforcement Learning**: Agent → Environment → Learn optimal behavior
  - No labeled data needed
  - Learn from rewards/penalties
  - Sequential decision making
  - Trial and error learning

**Example**:
- **CNN**: "Here are 10,000 cat pictures, learn to recognize cats"
- **RL**: "Try different moves in this game, I'll tell you when you win/lose"

### Sequence Processing Evolution

```
RNN (1990s)
  ↓
  Problem: Can't remember long-term (vanishing gradients)
  ↓
LSTM (1997)
  ↓
  Problem: Sequential (slow), complex gates
  ↓
Transformer (2017)
  ↓
  Solution: Parallel processing + attention = SOTA
```

**Read [COMPARISON.md](COMPARISON.md) for detailed differences!**

## Getting Started

### 1. Choose Your Project

**New to ML?** Start with:
1. **RL** - Most intuitive (agent learns to play GridWorld)
2. **CNN** - Visual and concrete (image processing)

**Have ML basics?** Jump to:
- **LSTM** - If you know RNNs
- **Transformer** - For modern architectures

### 2. Build & Test

```bash
cd <project>  # e.g., cd rl
mkdir build && cd build
cmake ..
make
./tests  # Watch tests fail (Red phase)
```

### 3. Implement Functions

Open the source files and look for `TODO` comments:

```cpp
double QLearningAgent::get_q_value(const State& state, int action) const {
    // TODO: Return Q-value for state-action pair
    // Return 0.0 if state hasn't been seen before
    //
    // Hints:
    // - Use q_table_.find(state.features)
    // - Check if action index is valid

    return 0.0; // PLACEHOLDER - IMPLEMENT ME!
}
```

### 4. Run Tests Again

```bash
make
./tests  # Watch tests pass (Green phase)
```

## TDD Workflow

```
1. Read README → Understand architecture
2. Run tests   → See failures (Red)
3. Implement   → Fill in TODOs
4. Run tests   → See passes (Green)
5. Refactor    → Clean up code
6. Repeat      → Next function
```

## What You'll Learn

### Reinforcement Learning
- Q-learning algorithm
- Exploration vs exploitation
- Temporal difference learning
- Value functions

### CNN
- Convolution operation
- Pooling (downsampling)
- Feature extraction
- Image classification pipeline

### RNN
- Recurrent connections
- Hidden state
- Sequence processing
- Temporal dependencies

### LSTM
- Gating mechanisms
- Long-term memory
- Cell state
- Vanishing gradient solution

### Transformer
- Self-attention mechanism
- Multi-head attention
- Positional encoding
- Modern NLP architecture

## Requirements

- **C++17** compiler (g++, clang++)
- **CMake 3.14+** (downloads Google Test automatically)
- **Make** (optional, for simple builds)

```bash
# macOS
brew install cmake

# Ubuntu/Debian
sudo apt-get install cmake build-essential
```

## Project Features

✅ **Skeleton code** - Just fill in TODOs
✅ **Comprehensive tests** - Know when you're done
✅ **Detailed hints** - Formulas and guidance included
✅ **Real architectures** - Used in production
✅ **Pure C++17** - No heavy dependencies
✅ **Build options** - CMake or simple Makefile

## Learning Path Recommendations

### For Beginners
```
1. RL       (Most intuitive - agent learns through play)
2. CNN      (Visual - understand filters and features)
3. RNN      (Sequences - learn about memory)
4. LSTM     (Advanced - understand gates)
5. Transformer (Modern - attention mechanism)
```

### For CS Students
```
1. CNN      (If you know linear algebra)
2. RNN/LSTM (Sequential processing)
3. Transformer (State of the art)
4. RL       (Different paradigm - decisions)
```

### For Fast Learners
```
Jump to any project that interests you!
Each is self-contained with full documentation.
```

## Common Questions

**Q: Why C++ and not Python?**
A: Understanding the math and algorithms deeply. No black-box libraries. You build everything from scratch.

**Q: Do I need to implement backpropagation?**
A: Not in these projects. Focus is on forward pass and understanding architecture. Backprop can be added later.

**Q: Can I use these in production?**
A: These are educational implementations. For production, use PyTorch, TensorFlow, or JAX.

**Q: Which project is most useful?**
A:
- **Transformer** - Most relevant today (GPT, BERT, etc.)
- **RL** - Unique paradigm, useful for robotics/games
- **CNN** - Essential for computer vision

## Next Steps After Completing

### ✅ Available Now: Training Extension

**Add backpropagation and training to CNN!**

See `cnn/TRAINING_GUIDE.md` - includes:
- ✅ Backpropagation through all layers
- ✅ Loss functions (Cross-entropy, MSE)
- ✅ Optimizers (SGD, SGD+Momentum, Adam)
- ✅ Dataset loading (MNIST, synthetic)
- ✅ Complete training loop

**Time:** 8-10 hours | **Difficulty:** Medium-Hard

### Future Extensions

1. **Add to Other Projects** - Backprop for RNN/LSTM/Transformer
2. **Train on Real Data** - CIFAR-10, ImageNet, text datasets
3. **Compare with PyTorch** - See how frameworks implement these
4. **Build Hybrid Models** - Combine architectures (CNN+RL, etc.)

## Contributing

Improvements welcome:
- Clearer hints or comments
- Additional test cases
- Bug fixes
- Documentation improvements

## License

Educational project - use freely for learning!

---

**Ready to start?**

```bash
cd rl              # Start with RL
# or
cd transformer     # Jump to modern architecture
# or
cd cnn            # Learn computer vision

# Then:
mkdir build && cd build
cmake .. && make
./tests
```

**Happy learning!** 🚀

See [COMPARISON.md](COMPARISON.md) for detailed architecture comparison.
