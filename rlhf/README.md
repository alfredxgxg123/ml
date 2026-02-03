# RLHF (Reinforcement Learning from Human Feedback)

**The technique that made ChatGPT helpful, harmless, and honest.**

## What is RLHF?

RLHF is a 3-stage process to align language models with human preferences:

### Stage 1: Supervised Fine-Tuning (SFT)
Train base model on high-quality demonstrations
```
Input: "Explain quantum computing"
Output: [Human-written quality answer]
→ Fine-tune model to imitate demonstrations
```

### Stage 2: Reward Model Training
Train model to predict human preferences
```
Given: Model output A and output B
Human: "A is better"
→ Train reward model: R(A) > R(B)
```

### Stage 3: RL Optimization (PPO)
Optimize policy using learned reward model
```
Generate response → Get reward from RM → Update with PPO
```

## The Complete Pipeline

```
┌─────────────┐
│  Base LM    │ (GPT, LLaMA, etc.)
└──────┬──────┘
       │
       ↓ Stage 1: SFT
┌─────────────┐
│  SFT Model  │ (Imitates demos)
└──────┬──────┘
       │
       ├→ Stage 2: Collect comparisons
       │  Human: A > B, C > D, ...
       │
       ↓  Train reward model
┌─────────────┐
│ Reward Model│ (Scores responses)
└──────┬──────┘
       │
       ↓ Stage 3: RL (PPO)
┌─────────────┐
│  RLHF Model │ (Aligned with humans!)
└─────────────┘
```

## What You'll Implement

### 1. Supervised Fine-Tuning (`sft.cpp`)
- Load pre-trained model
- Fine-tune on demonstrations
- Cross-entropy loss

### 2. Reward Model (`reward_model.cpp`)
- Architecture: Same as SFT, but outputs scalar reward
- Training: Pairwise ranking loss
- Input: response → Output: reward score

### 3. Comparison Dataset (`comparison_dataset.cpp`)
- Store pairs: (prompt, response_A, response_B, preference)
- Human labels: which response is better?
- Sample pairs for training

### 4. PPO for LLMs (`ppo_llm.cpp`)
- Adapt PPO for language models
- Generate responses
- Score with reward model
- Update policy with PPO

### 5. Complete RLHF Pipeline (`rlhf_trainer.cpp`)
- Orchestrate all 3 stages
- Track metrics
- Save checkpoints

## Stage 1: Supervised Fine-Tuning

### Goal
Make model follow instructions and produce quality outputs

### Data Format
```json
{
  "prompt": "Write a Python function to compute fibonacci",
  "completion": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)"
}
```

### Training
```cpp
// Standard supervised learning
for (prompt, completion) in dataset:
    logits = model.forward(prompt + completion)
    loss = cross_entropy(logits, completion)
    model.backward(loss)
```

## Stage 2: Reward Model Training

### Goal
Learn to score responses according to human preferences

### Data Format
```json
{
  "prompt": "Explain gravity",
  "response_chosen": "Gravity is a force...",
  "response_rejected": "idk lol"
}
```

### Loss Function (Bradley-Terry Model)
```
L = -log(σ(R(y_chosen) - R(y_rejected)))

Where:
- R(y) = reward model score
- σ = sigmoid function
- Goal: R(chosen) > R(rejected)
```

### Training
```cpp
// Pairwise ranking
double r_chosen = reward_model(prompt, response_chosen);
double r_rejected = reward_model(prompt, response_rejected);
double loss = -log(sigmoid(r_chosen - r_rejected));
```

## Stage 3: RL Optimization

### Goal
Maximize reward from reward model while staying close to SFT model

### Objective
```
maximize: E[R(y)] - β * KL(π || π_SFT)

Where:
- R(y) = reward from reward model
- KL(π || π_SFT) = KL divergence from SFT model
- β = KL penalty coefficient
```

### Why KL Penalty?
Prevent model from gaming the reward model
```
Without KL: Model might output gibberish that tricks RM
With KL: Model stays close to sensible SFT outputs
```

### Training Loop
```cpp
for episode in range(num_episodes):
    // 1. Generate response
    response = policy.generate(prompt)

    // 2. Get reward
    reward = reward_model.score(prompt, response)

    // 3. Compute KL penalty
    kl_penalty = KL_divergence(policy, sft_model)
    total_reward = reward - beta * kl_penalty

    // 4. Update with PPO
    ppo_agent.update(prompt, response, total_reward)
```

## Key Challenges

### 1. Reward Hacking
**Problem:** Model finds loopholes in reward model
**Example:** Outputs very long responses (reward model likes length)
**Solution:** KL penalty, diverse reward signals

### 2. Mode Collapse
**Problem:** Model becomes too conservative
**Example:** Always outputs same safe response
**Solution:** Entropy bonus, temperature tuning

### 3. Distribution Shift
**Problem:** RL explores beyond training distribution
**Example:** Weird outputs never seen by reward model
**Solution:** Stay close to SFT (KL penalty)

### 4. Scaling
**Problem:** Training is expensive (need 2 models)
**Example:** Policy (trainable) + Reward Model (frozen)
**Solution:** Efficient implementations, smaller reward models

## Hyperparameters

### SFT Stage
```
Learning rate: 1e-5 to 5e-5
Epochs: 1-3 (don't overfit!)
Batch size: 8-32
```

### Reward Model
```
Learning rate: 1e-5
Margin: 0.0 to 0.5
Batch size: 16-64
```

### RL Stage
```
PPO clip ε: 0.2
KL coefficient β: 0.01 to 0.1
Learning rate: 1e-6 (smaller than SFT!)
Rollout batch: 128-512 prompts
```

## Metrics to Track

### SFT Stage
- Perplexity (lower = better)
- Accuracy on validation prompts

### Reward Model
- Accuracy on held-out comparisons
- Should be > 60-70%

### RL Stage
- Average reward (increasing)
- KL divergence from SFT (should stay bounded)
- Human eval win rate

## Implementation Order

### Phase 1: SFT (Warmup)
1. Load demonstrations dataset
2. Implement SFT training loop
3. Fine-tune model

### Phase 2: Reward Model
4. Load comparison dataset
5. Implement pairwise loss
6. Train reward model
7. Validate accuracy

### Phase 3: RL
8. Integrate PPO with language model
9. Implement KL penalty
10. Complete RLHF training loop

## ChatGPT Architecture

**Actual ChatGPT training (simplified):**
```
1. SFT: GPT-3.5 + 13k demonstrations → SFT model
2. RM: 50k comparisons → Reward Model
3. PPO: 30k prompts, ~1M samples → ChatGPT
```

**Why it works:**
- SFT gives strong baseline
- Reward model captures human preferences
- PPO optimizes for preferences at scale

## Variants

### RLAIF (AI Feedback)
Replace human comparisons with AI model
```
Human: A > B (expensive, slow)
AI: A > B (cheap, fast, scales!)
```

### DPO (Direct Preference Optimization)
Skip reward model entirely!
```
RLHF: SFT → RM → PPO (3 stages)
DPO: SFT → Direct optimization (2 stages)
```

### Constitutional AI
Use AI to critique and revise responses
```
1. Generate response
2. AI critiques: "This could be harmful because..."
3. AI revises: [Better response]
4. Train on revisions
```

## Applications

- **ChatGPT:** General-purpose chat
- **GitHub Copilot:** Code generation aligned with good practices
- **Claude:** Helpful, harmless, honest assistant
- **Character.AI:** Engaging conversations

## Build & Test

```bash
cd rlhf
mkdir build && cd build
cmake ..
make
./rlhf_tests
```

## Resources

- **InstructGPT Paper:** "Training language models to follow instructions with human feedback"
- **Anthropic:** "Constitutional AI"
- **DeepMind:** "Sparrow"

**This is how ChatGPT learned to be helpful!** 🤖✨
