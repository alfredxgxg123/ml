# PPO (Proximal Policy Optimization)

**State-of-the-art policy gradient algorithm used by ChatGPT, OpenAI Five, and more.**

## What is PPO?

PPO is an advanced reinforcement learning algorithm that:
- Learns policies (what action to take) directly
- Uses clipping to prevent destructive policy updates
- More stable than vanilla policy gradients
- Used to train ChatGPT from human feedback

## Key Concepts

### Policy Gradient Methods

Unlike Q-learning (value-based), PPO directly learns the policy:
```
Q-Learning: Learn Q(s,a) → derive policy
Policy Gradient: Learn π(a|s) directly
```

### The PPO Objective

```
L^CLIP(θ) = E[min(
    r_t(θ) * A_t,
    clip(r_t(θ), 1-ε, 1+ε) * A_t
)]

Where:
- r_t(θ) = π_θ(a|s) / π_θ_old(a|s)  (probability ratio)
- A_t = advantage (how much better than expected)
- ε = clip parameter (typically 0.2)
```

### Why Clipping?

**Problem:** Large policy updates can destroy learning
**Solution:** Clip ratio to [1-ε, 1+ε]

```
If advantage > 0 (good action):
  Increase probability, but not too much (clip at 1+ε)

If advantage < 0 (bad action):
  Decrease probability, but not too much (clip at 1-ε)
```

### Generalized Advantage Estimation (GAE)

Better advantage estimation:
```
A^GAE = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...

Where δ_t = r_t + γV(s_{t+1}) - V(s_t)
```

## What You'll Implement

### 1. Policy Network (`policy_network.cpp`)
- Neural network that outputs action probabilities
- Forward pass: state → action distribution
- Sample actions from distribution

### 2. Value Network (`value_network.cpp`)
- Estimates state value V(s)
- Used for advantage computation
- Critic in actor-critic framework

### 3. GAE (`gae.cpp`)
- Generalized Advantage Estimation
- Compute advantages from trajectories
- Balance bias vs variance

### 4. Trajectory Buffer (`trajectory_buffer.cpp`)
- Store experiences (s, a, r, s')
- Compute returns and advantages
- Sample mini-batches for training

### 5. PPO Agent (`ppo_agent.cpp`)
- Main PPO algorithm
- Collect trajectories
- Update policy with clipped objective
- Update value function

## Implementation Order

### Phase 1: Networks (Start Here)
1. **PolicyNetwork::forward()** - Output action probabilities
2. **PolicyNetwork::sample_action()** - Sample from distribution
3. **ValueNetwork::forward()** - Estimate state value

### Phase 2: Advantage Estimation
4. **compute_td_error()** - Temporal difference error
5. **compute_gae()** - Generalized advantage estimation
6. **compute_returns()** - Discounted returns

### Phase 3: PPO Algorithm
7. **TrajectoryBuffer** - Store and sample experiences
8. **compute_ratio()** - Probability ratio for PPO
9. **compute_ppo_loss()** - Clipped objective
10. **PPOAgent::update()** - Complete PPO update

## PPO vs Q-Learning

| Aspect | Q-Learning | PPO |
|--------|-----------|-----|
| **Learns** | Value function Q(s,a) | Policy π(a\|s) directly |
| **Action selection** | Argmax Q(s,a) | Sample from π(a\|s) |
| **Updates** | Can be unstable | Clipped updates (stable) |
| **For continuous actions** | Difficult | Natural |
| **Sample efficiency** | More efficient | Less efficient |
| **Stability** | Can diverge | Very stable |

## When to Use PPO

**Use PPO for:**
- Continuous action spaces (robot control)
- High-dimensional actions
- When stability is critical
- Fine-tuning language models (RLHF)

**Use Q-Learning for:**
- Discrete actions
- Sample efficiency is critical
- Simpler environments

## PPO in Practice

**ChatGPT Training:**
```
1. Supervised Fine-Tuning (SFT) → Initial model
2. Reward Model Training → Learn preferences
3. PPO → Optimize policy against reward model
```

**PPO hyperparameters:**
- Clip ε: 0.2 (standard)
- Learning rate: 3e-4
- GAE λ: 0.95
- Discount γ: 0.99
- Epochs per update: 4-10
- Mini-batch size: 64

## Algorithm Pseudocode

```python
for iteration in range(num_iterations):
    # 1. Collect trajectories
    trajectories = []
    for episode in range(episodes_per_iteration):
        trajectory = collect_trajectory(policy)
        trajectories.append(trajectory)

    # 2. Compute advantages
    advantages = compute_gae(trajectories, value_network)

    # 3. Update policy (multiple epochs)
    for epoch in range(ppo_epochs):
        for mini_batch in shuffle(trajectories):
            # Compute ratio
            ratio = policy_new(a|s) / policy_old(a|s)

            # Clipped objective
            L_clip = min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)

            # Update policy to maximize L_clip
            policy.update(-gradient(L_clip))

    # 4. Update value function
    value_network.update(trajectories)
```

## Build & Test

```bash
cd ppo
mkdir build && cd build
cmake ..
make
./ppo_tests
```

## Key Implementation Details

### Probability Ratio
```cpp
// Old policy (frozen)
double old_prob = old_policy.probability(state, action);

// New policy (being trained)
double new_prob = policy.probability(state, action);

// Ratio
double ratio = new_prob / old_prob;
```

### Clipping
```cpp
double clip_ratio(double ratio, double epsilon) {
    return std::clamp(ratio, 1.0 - epsilon, 1.0 + epsilon);
}

// PPO objective
double L1 = ratio * advantage;
double L2 = clip_ratio(ratio, 0.2) * advantage;
double L_clip = std::min(L1, L2);
```

### GAE Computation
```cpp
double gae = 0.0;
for (int t = T-1; t >= 0; --t) {
    double delta = rewards[t] + gamma * values[t+1] - values[t];
    gae = delta + gamma * lambda * gae;
    advantages[t] = gae;
}
```

## Applications

- **Robotics:** Stable robot control learning
- **Games:** OpenAI Five (Dota 2), AlphaStar (StarCraft)
- **LLMs:** ChatGPT, Claude, GPT-4 (RLHF uses PPO)
- **Autonomous vehicles:** Driving policy learning

## Advanced Topics

After completing basic PPO:
1. **PPO with KL penalty** - Alternative to clipping
2. **Multi-agent PPO** - Coordinate multiple agents
3. **PPO for transformers** - Fine-tune language models
4. **Parallel PPO** - Vectorized environments

## Resources

- **Original Paper:** "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)
- **Blog:** OpenAI Spinning Up - PPO
- **Code:** OpenAI Baselines, Stable Baselines3

Good luck! PPO is how ChatGPT learns from feedback! 🚀
