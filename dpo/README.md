# DPO (Direct Preference Optimization)

**Simpler, more efficient alternative to RLHF - no reward model needed!**

## What is DPO?

DPO directly optimizes policies from preferences, skipping the reward model:

```
RLHF: SFT → Reward Model → PPO (3 stages, complex)
DPO:  SFT → Direct optimization (2 stages, simple!)
```

## Key Insight

**RLHF does this:**
1. Learn reward model R(x,y) from preferences
2. Optimize policy with RL: max E[R(x,y)] - β KL(π||π_ref)

**DPO realizes:**
"We can optimize preferences directly without reward model!"

## The DPO Objective

### Loss Function
```
L_DPO = -log σ(
    β log(π_θ(y_w|x) / π_ref(y_w|x)) -
    β log(π_θ(y_l|x) / π_ref(y_l|x))
)

Where:
- y_w = winning/chosen response
- y_l = losing/rejected response
- π_θ = policy being trained
- π_ref = reference policy (frozen SFT)
- β = temperature parameter
- σ = sigmoid function
```

### Intuition
```
Increase probability of chosen response (y_w)
Decrease probability of rejected response (y_l)
Stay close to reference policy (KL constraint implicit)
```

## DPO vs RLHF

| Aspect | RLHF | DPO |
|--------|------|-----|
| **Stages** | 3 (SFT → RM → PPO) | 2 (SFT → DPO) |
| **Reward model** | Need to train | Not needed! |
| **Complexity** | High (RL training) | Lower (supervised) |
| **Stability** | Can be unstable | More stable |
| **Memory** | 2 models in memory | 1 model + reference |
| **Training time** | Slower | Faster |
| **Performance** | State-of-art | Comparable |

## Advantages of DPO

### 1. Simpler Pipeline
```
RLHF:
┌───┐   ┌──────────┐   ┌────┐
│SFT│ → │Reward Model│ → │PPO │
└───┘   └──────────┘   └────┘
 ↓           ↓            ↓
Model     Need to      Complex
        train RM     RL training

DPO:
┌───┐   ┌────────────┐
│SFT│ → │Direct Opt. │
└───┘   └────────────┘
 ↓            ↓
Model    Supervised!
```

### 2. No Reward Model = No Reward Hacking
RLHF can game reward model; DPO can't!

### 3. More Stable
No RL instabilities, just supervised learning

### 4. Less Memory
Don't need to load reward model during training

## What You'll Implement

### 1. DPO Loss (`dpo_loss.cpp`)
- Compute log probabilities
- Calculate probability ratios
- Implement DPO objective

### 2. Preference Dataset (`preference_dataset.cpp`)
- Load preference pairs
- Same format as RLHF comparisons
- Batch sampling

### 3. DPO Trainer (`dpo_trainer.cpp`)
- Forward pass: compute log probs
- Backward pass: gradient of DPO loss
- Update policy

### 4. Reference Policy (`reference_policy.cpp`)
- Frozen copy of SFT model
- Used for KL constraint
- Efficient caching

## Implementation Details

### Computing Log Probabilities

```cpp
// Given: prompt x, response y, model π

double compute_log_prob(Model& model, string x, string y) {
    // 1. Tokenize
    auto tokens = tokenize(x + y);

    // 2. Forward pass
    auto logits = model.forward(tokens);

    // 3. Get log probs of actual tokens
    double log_prob = 0.0;
    for (int i = 0; i < y.length(); i++) {
        log_prob += log_softmax(logits[i])[tokens[i]];
    }

    return log_prob;
}
```

### DPO Loss Computation

```cpp
// Given: preference pair (x, y_w, y_l)

// Policy log probs
double log_pi_w = compute_log_prob(policy, x, y_w);
double log_pi_l = compute_log_prob(policy, x, y_l);

// Reference log probs (frozen)
double log_ref_w = compute_log_prob(ref_policy, x, y_w);
double log_ref_l = compute_log_prob(ref_policy, x, y_l);

// Ratios
double logit_w = beta * (log_pi_w - log_ref_w);
double logit_l = beta * (log_pi_l - log_ref_l);

// DPO loss
double loss = -log(sigmoid(logit_w - logit_l));
```

### Gradient

The gradient has nice form:
```
∇_θ L = -β (
    σ(logit_l - logit_w) * ∇_θ log π_θ(y_w|x) -
    σ(logit_w - logit_l) * ∇_θ log π_θ(y_l|x)
)

Intuition:
- Push up log prob of chosen (y_w)
- Push down log prob of rejected (y_l)
- Weights determined by current preference strength
```

## Training Loop

```cpp
// 1. Initialize
Model policy = load_sft_model();
Model ref_policy = policy.copy();  // Freeze
ref_policy.freeze();

// 2. Train
for (batch in dataset) {
    for (prompt, y_chosen, y_rejected) in batch {
        // Compute log probs
        auto [log_pi_w, log_pi_l] = policy.log_probs(prompt, y_chosen, y_rejected);
        auto [log_ref_w, log_ref_l] = ref_policy.log_probs(prompt, y_chosen, y_rejected);

        // DPO loss
        loss = dpo_loss(log_pi_w, log_pi_l, log_ref_w, log_ref_l, beta);

        // Update
        policy.backward(loss);
        optimizer.step();
    }
}
```

## Hyperparameters

### Critical
- **β (beta)**: 0.1 to 0.5 (controls KL constraint)
  - Higher β: Stay closer to reference
  - Lower β: More aggressive optimization

### Standard
- **Learning rate**: 1e-6 to 1e-5
- **Batch size**: 32 to 128
- **Epochs**: 1-3
- **Max sequence length**: Same as SFT

### Tuning β

```
β too high (e.g., 1.0):
  Model barely changes from reference
  Underoptimized

β too low (e.g., 0.01):
  Model diverges from reference
  May output nonsense

Sweet spot: 0.1 - 0.3
```

## Implementation Order

### Phase 1: Loss Function
1. **compute_log_probs()** - Get log probabilities
2. **dpo_loss()** - Implement DPO objective
3. **dpo_gradient()** - Compute gradients

### Phase 2: Training Infrastructure
4. **PreferenceDataset** - Load and batch preferences
5. **ReferencePolicy** - Frozen model for reference
6. **DPOTrainer** - Complete training loop

### Phase 3: Evaluation
7. **compute_win_rate()** - Test against reference
8. **implicit_reward()** - Extract learned reward
9. **preference_accuracy()** - Validate on held-out pairs

## Key Differences from RLHF

### No On-Policy Sampling
**RLHF:** Generate responses, score, update (on-policy)
**DPO:** Use existing preferences (off-policy)

### No Value Network
**RLHF:** Need value network for advantage
**DPO:** No value network needed

### Direct Optimization
**RLHF:** Optimize via reward proxy
**DPO:** Optimize preferences directly

## When to Use DPO vs RLHF

**Use DPO when:**
- Want simpler pipeline
- Have static preference dataset
- Need faster training
- Memory constrained
- Want more stability

**Use RLHF when:**
- Need online data collection
- Have complex reward model
- Want explicit reward signals
- Need iterative refinement

## Real-World Usage

**Zephyr:** Used DPO instead of RLHF for 7B model
**Result:** Competitive with much larger models

**LLaMA 2:** Used both RLHF and DPO variants
**Finding:** DPO comparable, often better

**Anthropic:** Explored DPO for Constitutional AI

## Mathematical Connection

DPO is mathematically equivalent to RLHF with specific reward:

```
Implicit reward: r(x,y) = β log(π_θ(y|x) / π_ref(y|x))
```

So DPO actually learns a reward model implicitly!

## Extensions

### 1. Conservative DPO
Add regularization to prevent overoptimization

### 2. Iterative DPO
Re-generate preferences with current policy, repeat

### 3. Multi-objective DPO
Optimize multiple preference types simultaneously

### 4. DPO + Online RL
Combine DPO (offline) with PPO (online)

## Build & Test

```bash
cd dpo
mkdir build && cd build
cmake ..
make
./dpo_tests
```

## Debugging Tips

**Loss not decreasing:**
- Check β value (try 0.1-0.3)
- Verify log probs are correct
- Check preference labels

**Model outputs nonsense:**
- β too low (increase to 0.3-0.5)
- Train for fewer epochs
- Use smaller learning rate

**Model doesn't improve:**
- β too high (decrease to 0.1-0.2)
- Check dataset quality
- Try more training data

## Resources

- **Original Paper:** "Direct Preference Optimization" (Rafailov et al., 2023)
- **Blog:** HuggingFace - DPO Explained
- **Code:** TRL library (Transformers + RL)

**DPO is the future of preference optimization!** 🚀
