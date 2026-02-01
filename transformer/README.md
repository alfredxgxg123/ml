# Transformer Project - "Attention Is All You Need"

A TDD project for learning Transformer architecture through implementation.

## What You'll Implement

### Core Components

1. **Matrix** (`src/matrix.cpp`) - Linear algebra
   - Matrix multiplication, transpose
   - Softmax activation
   - Layer normalization

2. **Scaled Dot-Product Attention** (`src/attention.cpp`)
   - Formula: `Attention(Q, K, V) = softmax(QK^T / √d_k) V`
   - Query, Key, Value mechanism

3. **Multi-Head Attention** (`src/multi_head_attention.cpp`)
   - Split into multiple attention heads
   - Parallel attention mechanisms
   - Concatenate and project

4. **Positional Encoding** (`src/positional_encoding.cpp`)
   - Add position information
   - Sin/cos encoding

5. **Feed-Forward Network** (`src/feed_forward.cpp`)
   - Two-layer network with ReLU
   - Applied position-wise

6. **Transformer Block** (`src/transformer_block.cpp`)
   - Multi-head attention + residual
   - Feed-forward + residual
   - Layer normalization

7. **Transformer** (`src/transformer.cpp`)
   - Stack of transformer blocks
   - Complete encoder architecture

## Key Concepts

### Self-Attention
```
For each position, compute:
1. Query (Q): "What am I looking for?"
2. Key (K): "What do I contain?"
3. Value (V): "What do I actually say?"

Attention weights = softmax(Q·K^T / √d_k)
Output = Attention weights · V
```

### Multi-Head Attention
```
Instead of single attention:
- Split into h heads
- Each head learns different patterns
- Concatenate results

Example: 8 heads can learn:
  Head 1: Subject-verb relationships
  Head 2: Object relationships
  Head 3: Long-range dependencies
  ...
```

### Positional Encoding
```
PE(pos, 2i) = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

Adds position information since attention has no notion of order.
```

### Transformer Block
```
Input
  ↓
Multi-Head Self-Attention
  ↓
Add & Norm (Residual Connection)
  ↓
Feed-Forward Network
  ↓
Add & Norm (Residual Connection)
  ↓
Output
```

## Build & Test

```bash
cd transformer

# Using CMake
mkdir build && cd build
cmake ..
make
./transformer_tests
```

## Implementation Order

1. Matrix operations (transpose, softmax, scale)
2. Basic attention mechanism
3. Positional encoding
4. Feed-forward network
5. Multi-head attention
6. Transformer block (with residuals)
7. Complete transformer

## Why Transformers?

- **Parallelization**: Unlike RNNs, all positions processed simultaneously
- **Long-range dependencies**: Attention can connect any two positions
- **No vanishing gradients**: Direct connections via attention
- **Interpretability**: Attention weights show what model focuses on

## Applications

- Machine translation
- Text generation (GPT)
- Image generation (Vision Transformers)
- Protein structure prediction (AlphaFold)

## Famous Transformer Models

- **BERT**: Encoder-only (understanding)
- **GPT**: Decoder-only (generation)
- **T5**: Encoder-decoder (translation)

Good luck! 🎯
