# CNN Training Extension - Backpropagation & Training Loop

**Add gradient computation and training capabilities to your CNN!**

## Overview

After implementing forward passes, this extension adds:
1. **Backpropagation** - Gradient computation through layers
2. **Loss Functions** - Cross-entropy and MSE
3. **Optimizers** - SGD, SGD+Momentum, Adam
4. **Dataset Loading** - MNIST and synthetic data
5. **Training Loop** - Complete training pipeline

## What You'll Implement

### 1. Loss Functions (`src/loss.cpp`)

**Cross-Entropy Loss:**
```
Forward:  L = -sum(y * log(p)) / batch_size
Backward: dL/dp = (p - y) / batch_size
```

**MSE Loss:**
```
Forward:  L = mean((p - y)^2)
Backward: dL/dp = 2(p - y) / n
```

### 2. Optimizers (`src/optimizer.cpp`)

**SGD:**
```cpp
θ = θ - α * ∇θ
```

**SGD with Momentum:**
```cpp
v = β * v + ∇θ
θ = θ - α * v
```

**Adam:**
```cpp
m = β1*m + (1-β1)*∇θ
v = β2*v + (1-β2)*∇θ^2
θ = θ - α * m_hat / (sqrt(v_hat) + ε)
```

### 3. Layer Backward Passes (`src/layer_trainable.cpp`)

**Dense Layer:**
```
dL/dW = input^T * grad_output
dL/db = sum(grad_output)
dL/dinput = grad_output * W^T
```

**ReLU:**
```
dL/dinput = grad_output * (input > 0)
```

### 4. Dataset Loading (`src/dataset.cpp`)

- Load MNIST binary format
- Normalize images [0, 255] → [0, 1]
- One-hot encode labels
- Batch creation and shuffling

### 5. Training Loop (`src/trainer.cpp`)

Complete training pipeline:
- Forward pass through network
- Loss computation
- Backward pass (gradient flow)
- Parameter updates
- Metrics tracking

## Implementation Order

### Phase 1: Loss & Optimizers (Start Here)
**Easiest - No dependencies**

1. **CrossEntropyLoss::forward()** (30 min)
   - Sum of -y * log(p)
   - Average over batch

2. **CrossEntropyLoss::backward()** (15 min)
   - Return (predictions - targets) / batch_size

3. **MSELoss::forward()** (20 min)
   - Mean squared difference

4. **MSELoss::backward()** (15 min)
   - 2 * (predictions - targets) / n

5. **SGD::step()** (20 min)
   - Simple: param -= lr * grad

6. **Adam::step()** (45 min)
   - Track first and second moments
   - Apply bias correction

### Phase 2: Backpropagation (Core ML)
**Medium - Requires understanding gradients**

7. **DenseLayerTrainable::backward()** (60 min)
   - Compute weight gradients
   - Compute bias gradients
   - Compute input gradients

8. **ReLUTrainable::backward()** (20 min)
   - Pass gradient where input > 0

### Phase 3: Dataset & Training Loop
**Easier - Mostly plumbing**

9. **SyntheticDataset** (30 min)
   - Generate random data for testing

10. **DataLoader::next_batch()** (30 min)
    - Batch creation
    - Index management

11. **Trainer::forward()** (20 min)
    - Chain layers

12. **Trainer::backward()** (30 min)
    - Reverse gradient flow

13. **Trainer::train_epoch()** (45 min)
    - Complete training loop

14. **Trainer::evaluate()** (30 min)
    - Validation loop

### Phase 4: MNIST (Optional)
**Advanced - File I/O**

15. **MNISTDataset::load_from_files()** (60 min)
    - Parse binary format
    - Handle endianness

## Build & Test

```bash
cd cnn/build

# Add training example to CMakeLists.txt first:
# add_executable(train_example ../src/train_example.cpp)
# target_link_libraries(train_example cnn_core)

cmake ..
make

# Run training example
./train_example
```

## Understanding Backpropagation

### The Chain Rule

```
Loss → Output Layer → Hidden Layer → Input

Forward: input → layer1 → layer2 → loss
Backward: loss → layer2 → layer1 → input
          (gradients flow backward)
```

### Example: 2-Layer Network

**Forward:**
```
input (x) → Dense1 → ReLU → Dense2 → output (y)
```

**Backward:**
```
dL/dy → Dense2.backward() → ReLU.backward() → Dense1.backward() → dL/dx

At each layer:
- Compute dL/dW (weight gradient)
- Pass dL/dinput backward
```

### Dense Layer Backward - Detailed

**Given:**
- Forward: `y = xW + b`
- Gradient from next layer: `dL/dy`

**Compute:**

1. **Weight gradient:**
```
dL/dW = x^T * dL/dy

Example (2x3 input, 3x2 weights):
x = [[1, 2, 3],      dL/dy = [[0.5, 0.3],
     [4, 5, 6]]               [0.2, 0.1]]

dL/dW = [[1, 4],  ^T   [[0.5, 0.3],
         [2, 5],    *    [0.2, 0.1]]
         [3, 6]]

     = [[1, 2, 3],     [[0.5, 0.3],
        [4, 5, 6]]  *   [0.2, 0.1]]
```

2. **Bias gradient:**
```
dL/db = sum(dL/dy, axis=0)
```

3. **Input gradient:**
```
dL/dx = dL/dy * W^T
```

### Why This Works

**Chain rule:**
```
dL/dW = dL/dy * dy/dW = dL/dy * x
dL/dx = dL/dy * dy/dx = dL/dy * W
```

## Optimizer Comparison

### SGD
- Simplest
- Can get stuck in local minima
- Sensitive to learning rate

### SGD + Momentum
- Accelerates in consistent directions
- Dampens oscillations
- Better than vanilla SGD

### Adam
- Adaptive learning rates per parameter
- Combines momentum + RMSprop
- Usually best choice
- Most widely used

### Which to Use?

- **Start with:** Adam (lr=0.001)
- **If slow:** Increase learning rate
- **If unstable:** Decrease learning rate or use SGD

## Training Tips

### Hyperparameters

**Learning Rate:**
- Too high: Loss explodes, NaN values
- Too low: Converges very slowly
- Good starting point: 0.001 (Adam), 0.01 (SGD)

**Batch Size:**
- Smaller (32): More noise, better generalization
- Larger (256): Faster, more stable
- Good default: 32-64

**Epochs:**
- Start with 10
- Watch validation loss
- Stop when val loss stops improving

### Debugging Training

**Loss is NaN:**
- Learning rate too high
- Exploding gradients
- Check for log(0) or divide by zero

**Loss not decreasing:**
- Learning rate too low
- Model too simple
- Bug in backward pass

**Train loss decreases, val loss increases:**
- Overfitting
- Need regularization
- Reduce model capacity

**Gradients are zero:**
- Dying ReLU (all negative inputs)
- Wrong gradient computation
- No gradient flow

### Verification

**Gradient Check:**
```cpp
// Numerical gradient
double eps = 1e-5;
param += eps;
double loss_plus = compute_loss();
param -= 2*eps;
double loss_minus = compute_loss();
double numerical_grad = (loss_plus - loss_minus) / (2*eps);

// Compare with computed gradient
double analytical_grad = param.gradient;
double diff = abs(numerical_grad - analytical_grad);
// Should be < 1e-5
```

## Complete Example

```cpp
// 1. Load data
MNISTDataset train_data;
train_data.load_from_files("train-images", "train-labels");
DataLoader train_loader(&train_data, 32, true);

// 2. Create model
std::vector<TrainableLayer*> layers;
layers.push_back(new DenseLayerTrainable(784, 128));
layers.push_back(new ReLUTrainable());
layers.push_back(new DenseLayerTrainable(128, 10));

// 3. Loss and optimizer
CrossEntropyLoss loss;
Adam optimizer(0.001);

// 4. Train
Trainer trainer(layers, &loss, &optimizer);
trainer.train(train_loader, val_loader, 10);

// 5. Evaluate
auto [loss, acc] = trainer.evaluate(test_loader);
std::cout << "Test Accuracy: " << acc << std::endl;
```

## After Completing This

You'll have a fully functional neural network trainer!

**Next steps:**
1. Add regularization (L2, dropout)
2. Add batch normalization
3. Implement learning rate scheduling
4. Add model checkpointing
5. Visualize training curves
6. Try different architectures

## Common Issues

**Q: Gradients are all zeros**
A: Check that you're caching input in forward pass. Dense layer needs `last_input_` for backward.

**Q: Loss is NaN**
A: Add epsilon to prevent log(0) in cross-entropy. Check for division by zero.

**Q: Training is very slow**
A: Start with small synthetic dataset. Full MNIST comes later.

**Q: Can't load MNIST files**
A: Use SyntheticDataset first to test training loop. MNIST loading is optional.

**Q: Backward pass is confusing**
A: Work through 2x2 example on paper. See how gradients flow backward.

## Time Estimates

- Loss functions: 2 hours
- Optimizers: 2 hours
- Dense layer backward: 2 hours
- Training loop: 2 hours
- Dataset loading: 2 hours (optional)

**Total:** 8-10 hours for complete training system

**Worth it?** YES! You'll understand how neural networks actually learn.

## Resources

**Backpropagation:**
- CS231n Lecture on Backpropagation
- "Yes you should understand backprop" - Andrej Karpathy

**Optimizers:**
- "An overview of gradient descent optimization algorithms" - Sebastian Ruder

**Adam Paper:**
- "Adam: A Method for Stochastic Optimization" - Kingma & Ba (2014)

---

**Ready to add training to your CNN?**

```bash
# Start with loss functions - they're the easiest
open src/loss.cpp

# Then optimizers
open src/optimizer.cpp

# Then backpropagation (the hard part!)
open src/layer_trainable.cpp
```

**Good luck! You're implementing the same backprop that trains GPT!** 🚀
