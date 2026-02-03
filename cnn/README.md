# CNN (Convolutional Neural Network) Project

A TDD project for learning CNN concepts through implementation.

## What You'll Implement

### Core Components

1. **Tensor** (`src/tensor.cpp`) - Multi-dimensional array
   - 1D, 2D, 3D, 4D tensor support
   - Element access and indexing
   - Fill, zeros, ones, random initialization

2. **Conv Layer** (`src/conv_layer.cpp`) - 2D Convolution
   - Sliding kernel over input
   - Handling stride and padding
   - Multiple input/output channels

3. **Pooling Layer** (`src/pooling_layer.cpp`) - Downsampling
   - Max pooling
   - Average pooling

4. **Activation Layer** (`src/activation.cpp`) - Non-linearity
   - ReLU: max(0, x)
   - Sigmoid: 1/(1+e^-x)
   - Tanh: tanh(x)

5. **Dense Layer** (`src/dense_layer.cpp`) - Fully connected
   - Matrix multiplication
   - Bias addition

6. **CNN** (`src/cnn.cpp`) - Network architecture
   - Layer composition
   - Forward pass through network

## Key Concepts

### Convolution
```
Input (1x5x5) * Kernel (3x3) -> Output (1x3x3)

For each output position:
  Slide kernel over input
  Element-wise multiply
  Sum all products
  Add bias
```

### Pooling
```
Max Pooling (2x2):
[1 2]
[3 4]  -> [4]  (max of window)

Average Pooling (2x2):
[1 2]
[3 4]  -> [2.5]  (average of window)
```

### Activation Functions
- **ReLU**: Removes negative values
- **Sigmoid**: Squashes to [0, 1]
- **Tanh**: Squashes to [-1, 1]

## Build & Test

```bash
cd cnn

# Using CMake
mkdir build && cd build
cmake ..
make
./cnn_tests

# Or using Make
make demo
./bin/cnn_demo
```

## Implementation Order

1. Tensor operations (constructors, indexing, fill)
2. Activation functions (easiest)
3. Pooling layer
4. Dense layer
5. Convolution layer (most complex)
6. CNN forward pass

## Example Architecture

```
Input (1x28x28)
  ↓
Conv(1->8, 3x3) → (8x26x26)
  ↓
ReLU
  ↓
MaxPool(2x2) → (8x13x13)
  ↓
Conv(8->16, 3x3) → (16x11x11)
  ↓
ReLU
  ↓
MaxPool(2x2) → (16x5x5)
  ↓
Flatten → (400)
  ↓
Dense(400->10) → (10)
```

Good luck! 🎯

---

## 🚀 Advanced Extension: Training & Backpropagation

**After completing the forward pass, add training capabilities!**

See **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** for the complete extension.

### What's Included:

1. **Backpropagation** - Gradient computation through all layers
2. **Loss Functions** - Cross-entropy and MSE with gradients
3. **Optimizers** - SGD, SGD+Momentum, Adam
4. **Dataset Loading** - MNIST and synthetic data
5. **Training Loop** - Complete training pipeline

### Quick Overview:

```cpp
// Create trainable network
DenseLayerTrainable layer1(784, 128);
ReLUTrainable relu();
DenseLayerTrainable layer2(128, 10);

// Define loss and optimizer
CrossEntropyLoss loss;
Adam optimizer(0.001);

// Train!
Trainer trainer(layers, &loss, &optimizer);
trainer.train(train_loader, val_loader, 10);
```

**Time to complete:** 8-10 hours

**What you'll learn:**
- How backpropagation actually works
- Gradient computation through layers
- How optimizers like Adam work
- Complete training pipeline

**Start with:** Loss functions (easiest), then optimizers, then backprop (hardest)
