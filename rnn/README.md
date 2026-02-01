# RNN (Recurrent Neural Network) Project

A TDD project for learning RNN concepts through implementation.

## What You'll Implement

### Core Components

1. **Matrix** (`src/matrix.cpp`) - Linear algebra operations
   - Matrix multiplication
   - Matrix-vector multiplication
   - Element-wise operations
   - Activation functions (tanh, sigmoid)

2. **RNN Cell** (`src/rnn_cell.cpp`) - Basic RNN unit
   - Forward pass: `h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)`
   - Hidden state computation

3. **RNN** (`src/rnn.cpp`) - Multi-layer RNN
   - Process sequences
   - Stack multiple layers
   - Maintain hidden states

## Key Concepts

### RNN Formula
```
h_t = tanh(W_ih * x_t + W_hh * h_{t-1} + b)

Where:
- h_t: hidden state at time t
- x_t: input at time t
- h_{t-1}: previous hidden state
- W_ih: input-to-hidden weights
- W_hh: hidden-to-hidden weights
- b: bias
```

### Sequence Processing
```
Input sequence: [x_1, x_2, x_3, ...]
                  ↓    ↓    ↓
RNN:           h_1 → h_2 → h_3 → ...
                  ↓    ↓    ↓
Outputs:       [y_1, y_2, y_3, ...]
```

## Build & Test

```bash
cd rnn

# Using CMake
mkdir build && cd build
cmake ..
make
./rnn_tests

# Or using Make
make demo
./bin/rnn_demo
```

## Implementation Order

1. Matrix indexing and basic operations
2. Matrix multiplication
3. Vector operations
4. Activation functions
5. RNN cell forward pass
6. Multi-layer RNN

## Applications

- Sequence modeling
- Time series prediction
- Natural language processing
- Speech recognition

Good luck! 🎯
