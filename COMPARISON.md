# ML Architectures Comparison

## What Problems Do They Solve?

### Reinforcement Learning (Q-Learning)
**Problem**: Agent learning optimal behavior through trial and error

**Type**: Not a neural network architecture - it's a learning paradigm

**Key Idea**: Learn which actions to take in different situations to maximize reward

**Input → Output**:
- Input: Current state (e.g., position in grid)
- Output: Best action to take
- Learning: Through rewards over time

**Use Cases**:
- Game playing (AlphaGo, Chess)
- Robotics (walking, grasping)
- Autonomous vehicles
- Resource management

**Example**:
```
State: Robot at position (2,3)
Q-table says: Q(state, "move right") = 5.2  ← Highest!
              Q(state, "move left") = 2.1
Action: Move right
Reward: +10 (reached goal!)
Update Q-value based on reward
```

---

### CNN (Convolutional Neural Network)
**Problem**: Understanding spatial/visual data with local patterns

**Type**: Neural network for grid-like data (images, video)

**Key Idea**: Use sliding filters to detect features (edges, shapes, objects)

**Input → Output**:
- Input: Image (28x28 pixels)
- Output: Class label (digit 0-9)
- Learning: Through labeled examples

**Use Cases**:
- Image classification
- Object detection
- Face recognition
- Medical imaging

**Example**:
```
Input: Photo of a cat
↓
Conv Layer 1: Detect edges
↓
Conv Layer 2: Detect shapes (ears, whiskers)
↓
Conv Layer 3: Detect cat features
↓
Output: "Cat" with 95% confidence
```

---

### RNN (Recurrent Neural Network)
**Problem**: Processing sequential data with short-term memory

**Type**: Neural network with loops for temporal data

**Key Idea**: Hidden state carries information from previous steps

**Input → Output**:
- Input: Sequence of values (stock prices over time)
- Output: Next value or sequence classification
- Learning: Through labeled sequences

**Use Cases**:
- Time series prediction
- Simple text generation
- Speech recognition
- Video analysis

**Example**:
```
Sequence: "The cat sat on the"
↓
Time 1: Process "The" → hidden state h1
Time 2: Process "cat" + h1 → hidden state h2
Time 3: Process "sat" + h2 → hidden state h3
...
Output: Predict next word "mat"
```

**Limitation**: Vanishing gradient problem - forgets long-term dependencies

---

### LSTM (Long Short-Term Memory)
**Problem**: Processing sequences with long-term memory

**Type**: Advanced RNN with gating mechanisms

**Key Idea**: Gates control what to remember, forget, and output

**Input → Output**:
- Input: Long sequence (paragraph of text)
- Output: Classification or next prediction
- Learning: Through sequences with long dependencies

**Use Cases**:
- Language modeling
- Machine translation
- Speech synthesis
- Long time series

**Example**:
```
Sequence: "The cat that I saw yesterday in the park was"

Forget Gate: Forget irrelevant details (park, yesterday)
Input Gate: Remember important info (cat, saw)
Cell State: Maintains long-term memory
Output Gate: Produce next word "cute"

Can remember "cat" even 10+ words later!
```

**Advantage over RNN**: Solves vanishing gradient, remembers long-term

---

### Transformer
**Problem**: Processing sequences with global attention, highly parallelizable

**Type**: Attention-based architecture (no recurrence!)

**Key Idea**: Attention allows each position to look at all other positions

**Input → Output**:
- Input: Sequence (sentence, image patches)
- Output: Sequence or classification
- Learning: Through self-attention mechanism

**Use Cases**:
- Machine translation (original use)
- Language models (GPT, BERT)
- Image generation (DALL-E, Stable Diffusion)
- Protein folding (AlphaFold)

**Example**:
```
Sentence: "The animal didn't cross the street because it was too tired"

Self-Attention:
- "it" attends to "animal" (high attention weight)
- "it" attends to "street" (low attention weight)
↓
Understands "it" refers to "animal", not "street"

All words processed in parallel (unlike RNN/LSTM)!
```

**Advantage over LSTM**: Parallel processing, better long-range dependencies

---

## Quick Comparison Table

| Architecture | Problem Type | Memory | Parallelizable | Long-term Deps | Best For |
|-------------|--------------|---------|----------------|----------------|----------|
| **RL** | Decision making | Q-table | Yes | N/A | Games, Control |
| **CNN** | Spatial patterns | None (feedforward) | Yes | No | Images, Vision |
| **RNN** | Sequences | Hidden state | No (sequential) | Poor | Short sequences |
| **LSTM** | Long sequences | Cell state + gates | No (sequential) | Good | Long sequences |
| **Transformer** | Any sequence | Attention | Yes | Excellent | Language, Any |

## Evolution Timeline

```
1990s: RNN → Basic sequence processing
1997: LSTM → Solved vanishing gradients
2012: CNN (AlexNet) → Computer vision revolution
2013: DQN → RL + Deep Learning
2017: Transformer → "Attention Is All You Need"
2018+: Transformers dominate NLP (BERT, GPT)
2020+: Transformers expand to vision, etc.
```

## When to Use What?

### Use **Reinforcement Learning** when:
- Agent needs to learn through interaction
- No labeled data, only rewards
- Sequential decision making
- Examples: Games, robotics, optimization

### Use **CNN** when:
- Working with images or spatial data
- Local patterns are important
- Translation invariance needed
- Examples: Photo classification, object detection

### Use **RNN** when:
- Short sequences (< 50 steps)
- Simple sequential patterns
- Low computational resources
- Examples: Simple time series, short text

### Use **LSTM** when:
- Long sequences (50-1000 steps)
- Need long-term memory
- Can't parallelize (sequential nature OK)
- Examples: Speech recognition, language modeling (pre-2017)

### Use **Transformer** when:
- Any sequence task (if you have compute!)
- Long-range dependencies critical
- Parallelization important for speed
- State-of-the-art performance needed
- Examples: Modern NLP, translation, GPT-style models

## Modern Trends (2024+)

- **Transformers everywhere**: Vision (ViT), Speech, Proteins
- **Hybrid models**: Combine CNN (for vision) + Transformer (for reasoning)
- **RL + Transformers**: Decision Transformers, AlphaGo evolution
- **Efficiency**: MobileCNN, Efficient Transformers for edge devices

## Key Insight

These aren't competing architectures - they solve different problems!

- **RL**: How to make decisions
- **CNN**: How to see patterns in images
- **RNN/LSTM**: How to process sequences
- **Transformer**: How to understand relationships in sequences

Modern systems often combine them:
- Self-driving car: CNN (see road) + RL (make driving decisions)
- ChatGPT: Transformer (understand/generate text) + RL (align with human preferences)
- AlphaGo: CNN (evaluate board) + RL (learn strategy)
