# Machine Learning Architectures - Complete TDD Learning

**From Q-Learning to ChatGPT: Learn fundamental and advanced ML through Test-Driven Development**

A comprehensive collection of 12 C++ projects covering everything from basic neural networks to cutting-edge LLM alignment techniques.

---

## 🎯 What You'll Build

### 5 Foundational Projects
Master the core architectures that power modern AI

### 7 Advanced Projects
Learn the techniques used to build ChatGPT, Claude, and GPT-4

**Total: ~100 hours of hands-on implementation | Industry-relevant skills | Production techniques**

---

## 📚 Project Structure

```
ml/
├── README.md                    # ← You are here
├── GETTING_STARTED.md          # Complete guide for foundations
├── COMPARISON.md               # Architecture deep-dive
├── ADVANCED_PROJECTS.md        # Advanced topics guide
├── PROJECT_SUMMARY.md          # Complete inventory
│
├── FOUNDATIONAL PROJECTS (5) - Start Here
│   ├── rl/                     # Reinforcement Learning (Q-Learning)
│   ├── cnn/                    # Convolutional Neural Networks + Training Extension
│   ├── rnn/                    # Recurrent Neural Networks
│   ├── lstm/                   # Long Short-Term Memory
│   └── transformer/            # Attention Mechanism
│
└── ADVANCED PROJECTS (7) - After Foundations
    ├── cuda/                   # GPU Programming & Acceleration
    ├── ppo/                    # Proximal Policy Optimization
    ├── rlhf/                   # RL from Human Feedback (ChatGPT!)
    ├── dpo/                    # Direct Preference Optimization
    ├── sft/                    # Supervised Fine-Tuning (coming)
    ├── rlaif/                  # RL from AI Feedback (coming)
    └── grpo/                   # Group Relative Policy Opt (coming)
```

---

## 🚀 Quick Start

### New to ML?
```bash
cd rl && mkdir build && cd build && cmake .. && make && ./rl_tests
# Read GETTING_STARTED.md for detailed guidance
```

### Want to Understand ChatGPT?
```bash
# 1. Complete Transformer first
cd transformer && mkdir build && cd build && cmake .. && make

# 2. Read about RLHF
cat ../rlhf/README.md

# 3. Implement the pipeline
cd ../../ppo && mkdir build && cd build && cmake .. && make
```

### Interested in GPU Programming?
```bash
cd cuda
cat README.md  # Comprehensive CUDA guide
mkdir build && cd build && cmake .. && make
```

---

## 📊 Complete Project Overview

### Foundational Projects (24-32 hours)

| Project | What It Does | Key Innovation | Difficulty | Time |
|---------|--------------|----------------|------------|------|
| **RL** | Agent learns through trial & error | Q-learning algorithm | ⭐ Easy | 4-6h |
| **CNN** | Understand spatial/visual data | Convolution filters | ⭐⭐ Medium | 5-7h |
| **RNN** | Process sequences | Hidden state memory | ⭐ Easy | 4-5h |
| **LSTM** | Long-term sequence memory | Forget/input/output gates | ⭐⭐ Medium | 5-6h |
| **Transformer** | Global attention mechanism | Self-attention | ⭐⭐⭐ Hard | 6-8h |

**Build:** Game agents, image classifiers, text generators, sequence models

### Advanced Projects (48-67 hours)

| Project | What It Does | Used In | Difficulty | Time |
|---------|--------------|---------|------------|------|
| **CUDA** | GPU parallel programming | PyTorch, TensorFlow | ⭐⭐⭐⭐ Expert | 15-20h |
| **PPO** | Policy gradient RL | ChatGPT RLHF, OpenAI Five | ⭐⭐⭐ Hard | 10-15h |
| **RLHF** | Learn from human feedback | ChatGPT, Claude, GPT-4 | ⭐⭐⭐⭐ Expert | 15-20h |
| **DPO** | Direct preference learning | Zephyr, LLaMA 2 | ⭐⭐⭐ Hard | 8-12h |
| **RLAIF** | AI feedback (not human) | Constitutional AI | ⭐⭐⭐ Hard | 10-12h |
| **SFT** | Fine-tune on demonstrations | All LLM training | ⭐⭐ Medium | 5-8h |
| **GRPO** | Group-based policy opt | DeepSeek R1 | ⭐⭐⭐ Hard | 10-12h |

**Build:** ChatGPT-style models, GPU-accelerated training, production RL systems

---

## 🎓 Learning Paths

### Path 1: Complete Beginner
**Goal:** Strong foundation | **Time:** 1 month part-time (24-32 hours)
```
Week 1: RL (GridWorld agent)
Week 2: CNN (Image classification)
Week 3: RNN + LSTM (Sequences)
Week 4: Transformer (Modern architecture)
```
**After:** ML engineering roles, understand papers

### Path 2: ChatGPT Deep Dive (Most Popular)
**Goal:** Understand ChatGPT training | **Time:** 6-8 weeks (60+ hours)
```
Foundations → Transformer + Basic RL
Alignment → PPO + RLHF + DPO
Extensions → RLAIF + Compare methods
```
**After:** LLM alignment roles, train your own models

### Path 3: GPU & Performance
**Goal:** ML systems & acceleration | **Time:** 4-5 weeks (40+ hours)
```
CNN + Training → CUDA → Optimize everything
```
**After:** GPU programming, understand PyTorch internals

### Path 4: Advanced RL
**Goal:** Modern RL | **Time:** 4-5 weeks (35+ hours)
```
Basic RL → PPO → Continuous control
```
**After:** RL engineering, robotics, game AI

### Path 5: Complete Mastery
**Goal:** Expert-level ML | **Time:** 3 months (~100 hours)
```
Month 1: All foundations
Month 2: CUDA + PPO + CNN Training
Month 3: RLHF + DPO + RLAIF + GRPO
```
**After:** Research-level understanding, any ML role

---

## 📖 Essential Documentation

### Start Here
1. **[GETTING_STARTED.md](GETTING_STARTED.md)** ⭐ - Foundations guide (15 pages)
2. **[ADVANCED_PROJECTS.md](ADVANCED_PROJECTS.md)** 🚀 - Advanced topics (6 pages)
3. **[COMPARISON.md](COMPARISON.md)** - Architecture comparison (8 pages)
4. **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)** - Complete inventory

### Special Guides
- `cnn/TRAINING_GUIDE.md` - Backpropagation & optimizers (8 pages)
- `cuda/README.md` - Complete CUDA tutorial (8 pages)
- `ppo/README.md` - PPO algorithm guide (10 pages)
- `rlhf/README.md` - Complete RLHF pipeline (12 pages)
- `dpo/README.md` - DPO deep-dive (10 pages)

---

## 🎯 What Makes This Special

✅ **Complete Modern AI Coverage** - From 1990s RNN to 2024 techniques
✅ **Test-Driven Development** - 100+ tests guide your implementation
✅ **Production Techniques** - Same algorithms as PyTorch, ChatGPT
✅ **60+ Pages of Guides** - ~15,000 lines of documentation
✅ **Progressive Difficulty** - Beginner to expert, step-by-step

---

## 💡 Key Concepts

### Foundational
- **Q-Learning:** `Q(s,a) = Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]`
- **Convolution:** Sliding filters detect features (edges → shapes → objects)
- **Self-Attention:** `Attention(Q,K,V) = softmax(QK^T/√d_k)V`

### Advanced
- **PPO:** `L^CLIP = min(r_t·A_t, clip(r_t,1-ε,1+ε)·A_t)` - Stable RL
- **RLHF:** SFT → Reward Model → PPO (ChatGPT's 3 stages)
- **DPO:** Skip reward model, optimize preferences directly

---

## 🛠️ Requirements

**Foundational:** C++17, CMake 3.14+, Make
**CUDA:** NVIDIA GPU, CUDA Toolkit 11.0+
**System:** 4GB+ RAM, 10GB+ disk

```bash
# macOS
brew install cmake

# Ubuntu
sudo apt-get install cmake build-essential
```

---

## 🚀 Build Any Project

```bash
cd <project>
mkdir build && cd build
cmake .. && make
./<project>_tests
```

---

## 💼 Career Applications

**ML Engineer:** Standard architectures, training, debugging
**LLM Alignment Engineer:** RLHF pipelines, preference learning
**GPU Programmer:** CUDA kernels, optimization
**AI Researcher:** Implement papers, design algorithms

---

## 🌟 What You Can Build

**After Foundations:** Image classifiers, game agents, text generators
**After Advanced:** ChatGPT-style models, GPU training, production RL systems

---

## 📈 Progress Checklist

### Foundations
- [ ] RL (12 functions, 34 tests)
- [ ] CNN (8 layers, 25 tests)
- [ ] RNN (5 functions, 15 tests)
- [ ] LSTM (6 functions, 18 tests)
- [ ] Transformer (7 components, 20 tests)

### Advanced
- [ ] CUDA (GPU programming)
- [ ] PPO (Policy optimization)
- [ ] RLHF (Complete pipeline)
- [ ] DPO (Direct optimization)

---

## 📚 Papers You'll Understand

- "Attention Is All You Need" (Transformer, 2017)
- "Proximal Policy Optimization" (PPO, 2017)
- "Training LMs to Follow Instructions" (InstructGPT, 2022)
- "Direct Preference Optimization" (DPO, 2023)

---

## 📊 Project Statistics

```
Projects:         12 (5 foundational + 7 advanced)
Documentation:    ~15,000 lines, 60+ pages
Tests:            100+ across all projects
Time:             ~100 hours (complete curriculum)
Coverage:         1997 (LSTM) → 2024 (latest techniques)
```

---

## 🎯 Success Metrics

After completion, you will:
- ✅ Understand how neural networks learn
- ✅ Know how transformers work
- ✅ Understand ChatGPT training
- ✅ Can implement any architecture
- ✅ Ready for ML engineering roles

---

## 💬 FAQ

**"Where to start?"** → RL for beginners, read GETTING_STARTED.md
**"Do projects in order?"** → Foundations: yes. Advanced: check prerequisites
**"How long?"** → Foundations: 1 month. Full: 3 months (part-time)
**"For beginners?"** → Yes! Starts basic, goes to expert
**"Help with jobs?"** → Yes! Production techniques used in industry

---

**From Q-Learning to ChatGPT. From CPU to GPU. From theory to practice.**

## Time to build the future of AI! 🚀

---

*Star ⭐ if this helps your ML journey!*
