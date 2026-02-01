# LSTM (Long Short-Term Memory) Project

A TDD project for learning LSTM concepts through implementation.

## What You'll Implement

### Core Components

1. **Matrix** (`src/matrix.cpp`) - Linear algebra
   - Vector operations
   - Hadamard product (element-wise multiplication)
   - Sigmoid and tanh activations

2. **LSTM Cell** (`src/lstm_cell.cpp`) - LSTM unit with gates
   - Forget gate
   - Input gate
   - Cell candidate
   - Output gate
   - Cell state update
   - Hidden state update

3. **LSTM** (`src/lstm.cpp`) - Multi-layer LSTM
   - Process sequences
   - Maintain cell and hidden states

## Key Concepts

### LSTM Formulas
```
f_t = σ(W_f · [h_{t-1}, x_t] + b_f)    Forget gate
i_t = σ(W_i · [h_{t-1}, x_t] + b_i)    Input gate
g_t = tanh(W_g · [h_{t-1}, x_t] + b_g) Cell candidate
o_t = σ(W_o · [h_{t-1}, x_t] + b_o)    Output gate
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t        Cell state
h_t = o_t ⊙ tanh(c_t)                  Hidden state

Where:
- σ = sigmoid function
- ⊙ = element-wise multiplication (Hadamard product)
- [h, x] = concatenation
```

### Gate Functions
```
Forget Gate (f_t): Decides what to forget from cell state
  - 0 = forget everything
  - 1 = remember everything

Input Gate (i_t): Decides what new information to store
  - Controls which values to update

Output Gate (o_t): Decides what to output
  - Filters cell state for output
```

### LSTM vs RNN
- **RNN**: Simple recurrence, vanishing gradients
- **LSTM**: Gates control information flow, solves vanishing gradients

## Build & Test

```bash
cd lstm

# Using CMake
mkdir build && cd build
cmake ..
make
./lstm_tests
```

## Implementation Order

1. Matrix operations (Hadamard product, activations)
2. Helper functions (sigmoid_vector, tanh_vector)
3. LSTM cell compute_gate helper
4. LSTM cell forward pass (all gates)
5. Multi-layer LSTM

## Applications

- Language modeling
- Machine translation
- Speech recognition
- Time series with long-term dependencies

Good luck! 🎯
