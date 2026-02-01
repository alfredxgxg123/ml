# Getting Started - Complete Guide

**Everything you need to start learning ML through TDD implementation.**

---

## 🚀 Quick Start (5 Minutes)

**Want to start coding immediately? Follow these steps:**

### 1. Pick a Project
```bash
cd /Users/alfredguan/workspace/ml

# Recommended for beginners:
cd rl              # Most intuitive - agent learns through play

# Or choose based on interest:
cd cnn             # Computer vision
cd rnn             # Sequence processing basics
cd lstm            # Advanced sequences with memory gates
cd transformer     # Modern AI (powers GPT, ChatGPT)
```

### 2. Build & Run Tests
```bash
mkdir build && cd build
cmake ..
make
./rl_tests         # or ./cnn_tests, ./rnn_tests, etc.
```

**Expected result:** Tests fail ❌ (This is good! It's TDD - test first, implement later)

### 3. Open Source File & Find First TODO
```bash
# Example for RL:
open ../src/grid_world.cpp

# Look for pattern:
// TODO: Implement ...
// Hints: ...
return PLACEHOLDER;
```

### 4. Implement → Test → Repeat
```
1. Read TODO comment and hints
2. Implement the function
3. Compile: make
4. Test: ./rl_tests --gtest_filter="*FunctionName*"
5. Debug if fails, celebrate if passes ✅
6. Move to next function
```

**That's it! You're doing TDD.** 🎉

---

## 📚 Complete Learning Strategy

### Choosing Your Starting Point

#### For Complete Beginners
**Start with Reinforcement Learning (RL)**

**Why?**
- Most intuitive and rewarding
- See an agent actually learn
- Visual feedback (GridWorld)
- Simple math (Q-value updates)
- Builds learning intuition

**Time:** 4-6 hours to complete

#### If You Have ML Background
**Start with CNN**

**Why?**
- Foundation for computer vision
- Understand convolution (core operation)
- Applies to Transformers later (Vision Transformers)
- Widely used in industry

**Time:** 5-7 hours to complete

#### If You Want Modern AI (GPT/ChatGPT)
**Follow this progression:**
```
RNN → LSTM → Transformer
```

**Why?**
- See evolution of sequence processing
- Understand why Transformers won
- Learn attention mechanism (key to modern AI)

**Time:** 12-18 hours for all three

---

## 🎯 Step-by-Step Workflow

### Phase 1: Understand the Architecture (30 minutes)

**Before writing any code:**

#### 1. Read Project README
```bash
cd rl
cat README.md
```

**Understand:**
- What problem does it solve?
- What's the key formula/algorithm?
- What are the main components?

#### 2. Study Header Files
```bash
cat include/environment.h
cat include/agent.h
```

**Look for:**
- Class structure
- Function signatures
- Documentation comments
- Data flow

#### 3. Draw a Diagram (pen and paper!)

**For RL:**
```
┌─────────────┐
│ Environment │
│ (GridWorld) │
└──────┬──────┘
       │ state
       ↓
  ┌────────┐
  │  Agent │
  └────┬───┘
       │ action
       ↓
┌─────────────┐
│ Environment │
└──────┬──────┘
       │ reward + next_state
       ↓
  ┌────────┐
  │  Agent │ ← Updates Q-table
  └────────┘
```

**For CNN:**
```
Input Image (28x28)
  ↓
Conv Layer (detect edges)
  ↓
ReLU (activation)
  ↓
MaxPool (downsample)
  ↓
Conv Layer (detect shapes)
  ↓
ReLU
  ↓
Dense Layer (classify)
  ↓
Output (class probabilities)
```

### Phase 2: Run Tests & Analyze Failures (5 minutes)

```bash
cd build
./rl_tests
```

**Read the output:**
```
[ RUN      ] GridWorldTest.ResetReturnsStartState
[  FAILED  ] GridWorldTest.ResetReturnsStartState
[ RUN      ] GridWorldTest.ValidPositionChecks
[  FAILED  ] GridWorldTest.ValidPositionChecks
```

**Each failure tells you what to implement next!**

### Phase 3: Implementation Loop (The Core Process)

This is where the actual learning happens. Follow this loop for each function:

#### Step 1: Pick the Simplest Function First

**Look for:**
- Helper functions (small, single purpose)
- No dependencies on other unimplemented functions
- Simple operations

**Implementation Order for RL:**
```
EASY (Start here):
1. position_to_state()      ← Just create a vector [x, y]
2. state_to_position()      ← Extract x, y from vector
3. is_valid_position()      ← Simple bounds check
4. is_obstacle()            ← Search vector for position

MEDIUM (Build on helpers):
5. reset()                  ← Uses position_to_state()
6. is_terminal()            ← Uses state_to_position()

HARD (Uses everything):
7. step()                   ← Main environment logic
8-12. Q-learning functions  ← Agent learning
```

**Implementation Order for CNN:**
```
EASY:
1. Tensor constructors      ← Initialize dimensions
2. Tensor indexing          ← compute_index() formulas
3. fill/random/zeros        ← Basic initialization

MEDIUM:
4. Activation functions     ← relu, sigmoid, tanh
5. Pooling layer           ← Simpler than convolution
6. Dense layer             ← Matrix multiplication

HARD:
7. Convolution layer       ← Sliding window, most complex
8. Multi-head attention    ← (for Transformer)
```

#### Step 2: Read TODO Comments Carefully

```cpp
State GridWorld::position_to_state(const Position& pos) const {
    // TODO: Convert position to state representation
    // State should have features = [x, y]
    //
    // Hints:
    // - Create State with vector {pos.x, pos.y}
    // - Cast integers to doubles

    return State(); // PLACEHOLDER - IMPLEMENT ME!
}
```

**Extract:**
- What's the input? `Position pos`
- What's the output? `State`
- What should it do? Convert (x,y) to State
- How? Create vector with [x, y]

#### Step 3: Implement the Function

**Start simple - make it work first:**

```cpp
State GridWorld::position_to_state(const Position& pos) const {
    // Create a vector with x and y as doubles
    std::vector<double> features = {
        static_cast<double>(pos.x),
        static_cast<double>(pos.y)
    };

    // Return State constructed from features
    return State(features);
}
```

**Tips:**
- Don't optimize yet - clarity over cleverness
- Add debug prints if unsure: `std::cout << "x=" << pos.x << std::endl;`
- Test with simple inputs mentally first
- Handle edge cases after it works

#### Step 4: Compile & Test

```bash
# Rebuild
make

# Test just this function
./rl_tests --gtest_filter="*PositionToState*"
```

**If it passes:** ✅
```
[  PASSED  ] 1 test.
```
Celebrate! Take a 2-minute break. Move to next function.

**If it fails:** ❌
```
Expected: state.features[0] == 0.0
  Actual: 0 (garbage value)
```

**Debug process:**
1. Read error message carefully
2. Check expected vs actual values
3. Add debug prints:
   ```cpp
   std::cout << "pos.x = " << pos.x << std::endl;
   std::cout << "features[0] = " << features[0] << std::endl;
   ```
4. Re-compile and run
5. Fix the issue
6. Remove debug prints

#### Step 5: Repeat for Next Function

**Build up complexity gradually:**
```
Simple helpers → Medium functions → Complex algorithms
```

**Track your progress:**
- Keep a note of which functions are done
- Tests passing: 5/34 → 10/34 → 25/34 → 34/34 ✅

---

## 🔧 Debugging Guide

### Common Issues & Solutions

#### Issue 1: "I don't understand the math"

**Solution: Work through example by hand**

**Example (Q-learning update):**
```
Given:
- Current Q(s,a) = 0
- Reward r = 10
- Next state max Q-value = 5
- Learning rate α = 0.5
- Discount γ = 0.9

Formula: Q(s,a) = Q(s,a) + α * (r + γ * max_Q' - Q(s,a))

Step by step:
1. Compute: r + γ * max_Q' = 10 + 0.9 * 5 = 14.5
2. TD error: 14.5 - Q(s,a) = 14.5 - 0 = 14.5
3. Update: α * TD_error = 0.5 * 14.5 = 7.25
4. New Q(s,a) = 0 + 7.25 = 7.25 ✓

Now code it:
double td_target = reward + gamma * max_next_q;
double td_error = td_target - current_q;
double new_q = current_q + alpha * td_error;
```

#### Issue 2: "Test fails but I think my code is right"

**Debug strategy:**
```cpp
// Add comprehensive prints
void MyClass::my_function(int input) {
    std::cout << "=== my_function called ===" << std::endl;
    std::cout << "Input: " << input << std::endl;

    int result = input * 2;
    std::cout << "Result: " << result << std::endl;

    std::cout << "Expected (from test): " << expected << std::endl;
    return result;
}
```

**Common bugs:**
- Off-by-one errors (0-indexed vs 1-indexed)
- Integer division vs float division: `5/2 = 2` vs `5.0/2.0 = 2.5`
- Row-major vs column-major indexing
- Forgetting to initialize variables
- Wrong variable scope

#### Issue 3: "Function depends on unimplemented function"

**Two options:**

**Option 1: Implement dependency first** (recommended)
```cpp
// Need get_q_value() for get_best_action()
// → Implement get_q_value() first, then get_best_action()
```

**Option 2: Stub temporarily**
```cpp
// Temporary stub
double get_q_value(State s, int a) {
    return 0.0; // TODO: implement later
}

// Now you can test get_best_action() logic
int get_best_action(State s) {
    // This will work with stub, test the logic
    ...
}
```

#### Issue 4: "Seg fault / Crash"

**Common causes:**
- Array out of bounds
- Null pointer dereference
- Uninitialized variable

**Debug:**
```cpp
// Add bounds checking
assert(index < data.size());

// Check for null
assert(ptr != nullptr);

// Initialize everything
std::vector<double> v(10, 0.0); // 10 elements, all 0
```

---

## 🎓 Three Learning Levels

### Level 1: Make Tests Pass (Essential)
**Goal:** Working implementation

**What to do:**
- Follow TODO hints
- Get tests passing
- Basic understanding of algorithm

**Time per project:** 4-6 hours

**Good for:**
- Getting through all 5 projects
- Understanding fundamentals
- Interview prep basics

### Level 2: Understand Deeply (Recommended)
**Goal:** True comprehension

**After tests pass, do this:**
- Explain each function out loud (seriously!)
- Draw diagrams of data flow
- Modify parameters and observe effects
- Answer these questions:
  - Why this algorithm?
  - What are the tradeoffs?
  - When would it fail?
  - How could it be improved?

**Example deep questions:**
- **RL:** Why does epsilon decrease over time?
- **CNN:** Why does convolution detect features?
- **LSTM:** How do gates solve vanishing gradients?
- **Transformer:** Why is attention better than RNNs?

**Time per project:** +3-4 hours

**Good for:**
- Deep understanding
- Technical interviews
- Building on these concepts

### Level 3: Master & Extend (Advanced)
**Goal:** Expertise through experimentation

**Extensions to try:**

**For RL:**
- Add different environments (cliff world, maze)
- Implement SARSA (different RL algorithm)
- Try different exploration strategies
- Visualize Q-values as heatmap

**For CNN:**
- Add batch normalization
- Implement dropout
- Try different architectures
- Visualize filters

**For Transformer:**
- Implement decoder
- Add masked attention
- Try different attention patterns
- Compare with RNN/LSTM performance

**Time per project:** +5-10 hours

**Good for:**
- Research preparation
- ML engineering roles
- Publishing/blogging

---

## ⏱️ Time Management

### Sprint Mode (1-2 weeks)
**3-4 hours per day:**
```
Day 1-2:  RL (6-8 hours)
Day 3-4:  CNN (6-8 hours)
Day 5:    RNN (4 hours)
Day 6:    LSTM (4-5 hours)
Day 7-9:  Transformer (6-8 hours)
Day 10:   Review & consolidate
```

### Steady Pace (1 month)
**1-2 hours per day:**
```
Week 1: RL
Week 2: CNN
Week 3: RNN + LSTM
Week 4: Transformer
```

### Relaxed (2-3 months)
**Few hours per week:**
```
Take your time
Deep dive into each
Build extensions
Read papers
```

### Realistic Session Plan

**Example: RL Project in 3 sessions**

**Session 1 (2 hours):**
```
0:00 - Read README, understand Q-learning
0:30 - Build project, see tests fail
0:45 - Implement position_to_state() ✅
1:00 - Implement state_to_position() ✅
1:15 - Implement is_valid_position() ✅
1:30 - Implement is_obstacle() ✅
1:45 - Coffee break
2:00 - Progress: 10/34 tests passing 🎉
```

**Session 2 (2 hours):**
```
Implement: reset(), is_terminal(), step()
Progress: 18/34 tests passing
```

**Session 3 (2.5 hours):**
```
Implement: All Q-learning functions
Progress: 34/34 tests passing! 🎉🎉🎉
```

---

## ✅ Do's and ❌ Don'ts

### Do's ✅

1. **Read tests first**
   ```bash
   # Tests tell you exactly what's expected
   cat tests/test_grid_world.cpp | grep -A 5 "TEST"
   ```

2. **Implement easy → hard**
   - Build confidence with small wins
   - Each function builds on previous

3. **Use compiler as guide**
   ```
   Compile error → Syntax issue, fix one at a time
   Linker error  → Missing implementation
   Runtime error → Logic bug, add debug prints
   ```

4. **Test incrementally**
   ```bash
   # Don't wait to test everything at once
   make && ./tests --gtest_filter="*Reset*"
   ```

5. **Take breaks when stuck**
   - 5-minute walk often solves problems
   - Rubber duck debugging (explain to someone/something)

6. **Track progress**
   ```markdown
   # Learning Log
   Day 1: Implemented 4 functions, 10/34 tests passing
   Day 2: Struggling with step(), figured out reward logic
   Day 3: All tests passing! 34/34 ✅
   ```

### Don'ts ❌

1. **Don't implement everything at once**
   - Overwhelming
   - Hard to debug
   - Breaks TDD cycle

2. **Don't skip documentation**
   - Header files have crucial info
   - TODOs have helpful hints
   - Tests show expected behavior

3. **Don't optimize prematurely**
   ```cpp
   // ❌ BAD: Trying to be clever before it works
   return std::transform(...complex lambda...);

   // ✅ GOOD: Make it work first
   std::vector<double> result;
   for (auto x : input) {
       result.push_back(x * 2);
   }
   return result;
   ```

4. **Don't ignore test failures**
   - Each failure is a learning opportunity
   - Error messages are hints
   - Fix one test at a time

5. **Don't copy-paste without understanding**
   - You're here to learn
   - Type it out, understand each line
   - Modify and experiment

6. **Don't get discouraged**
   - Bugs are normal (experts have them too!)
   - Struggle means learning is happening
   - Small steps compound into mastery

---

## 🎯 Project-Specific Tips

### Reinforcement Learning (RL)
**Key insight:** Agent learns from experience, not examples

**Focus on:**
1. Q-table structure (map of state → action values)
2. Epsilon-greedy (exploration vs exploitation)
3. Q-value update formula (temporal difference learning)
4. How rewards propagate backward

**Debug tips:**
- Print Q-table after each update
- Watch epsilon decrease over episodes
- Verify rewards are correct (goal=+10, obstacle=-5, step=-1)
- Visualize agent's path

**Victory condition:** Agent learns shortest path to goal!

**Common gotcha:**
```cpp
// ❌ Wrong: Updating wrong state
Q[current_state][action] += ...;

// ✅ Right: Use state features as key
Q[state.features][action] += ...;
```

### CNN
**Key insight:** Filters slide over image, detecting features

**Focus on:**
1. Index calculations (very tricky!)
2. Convolution sliding window
3. Padding and stride effects
4. How pooling reduces dimensions

**Debug tips:**
- Draw 3x3 convolution on paper first
- Verify output dimensions before values
- Check boundary conditions (padding)
- Print intermediate tensor shapes

**Victory condition:** Correct output dimensions + reasonable values!

**Common gotcha:**
```cpp
// ❌ Wrong: Forgetting to account for stride
output_size = (input_size - kernel_size) / stride;

// ✅ Right: Add 1 for output size
output_size = (input_size - kernel_size) / stride + 1;
```

### RNN
**Key insight:** Hidden state = short-term memory

**Focus on:**
1. Hidden state initialization (zeros)
2. State propagation through time
3. Matrix-vector multiplication
4. Tanh activation squashes to [-1,1]

**Debug tips:**
- Process 2-step sequence by hand
- Verify weight matrix dimensions (hidden × input)
- Check hidden state updates between steps
- Print hidden state at each timestep

**Victory condition:** Hidden state changes meaningfully over sequence!

### LSTM
**Key insight:** Gates control what to remember/forget

**Focus on:**
1. Four gates (forget, input, cell candidate, output)
2. Element-wise multiplication (Hadamard ⊙)
3. Cell state (long-term memory) vs hidden state (output)
4. When to use sigmoid [0,1] vs tanh [-1,1]

**Debug tips:**
- Implement one gate at a time
- Verify gate outputs in correct range
- Check cell state persistence across steps
- Compare with simple RNN behavior

**Victory condition:** Cell state retains information longer than RNN!

**Common gotcha:**
```cpp
// ❌ Wrong: Using same activation for all gates
forget_gate = tanh(...);  // Wrong!

// ✅ Right: Gates use sigmoid, cell uses tanh
forget_gate = sigmoid(...);  // [0,1]
cell_candidate = tanh(...);  // [-1,1]
```

### Transformer
**Key insight:** Attention lets all positions communicate

**Focus on:**
1. Scaled dot-product attention formula
2. Softmax applied row-wise
3. Matrix transpose for K^T
4. Positional encoding (sin/cos patterns)

**Debug tips:**
- Verify attention weights sum to 1 per row
- Check matrix dimensions carefully (most errors here!)
- Test softmax on 2×2 matrix first
- Visualize attention patterns

**Victory condition:** Attention weights make semantic sense!

**Common gotcha:**
```cpp
// ❌ Wrong: Forgetting to scale
scores = Q * K.transpose();

// ✅ Right: Scale by sqrt(d_k)
scores = Q * K.transpose() / sqrt(d_k);
```

---

## 📊 Progress Tracking

### Keep a Learning Journal

**Template:**
```markdown
# ML Learning Log

## Day 1: RL Project
Date: 2024-01-15
Time: 2 hours

### Implemented:
- position_to_state() ✅
- state_to_position() ✅
- is_valid_position() ✅

### Tests Passing: 10/34

### Learned:
- State representation is just [x, y] vector
- Bounds checking prevents out-of-grid moves

### Struggled With:
- step() function - confused about rewards
- When to return done=true

### Tomorrow:
- Work through step() logic on paper
- Implement reset() and is_terminal()
- Goal: 20/34 tests passing

### Notes:
- Q-learning formula makes more sense now
- Drawing the grid helped visualize the problem
```

### Celebrate Milestones 🎉

**Track these wins:**
- [ ] First test passes
- [ ] All helper functions work
- [ ] First core function works
- [ ] 25% tests pass
- [ ] 50% tests pass
- [ ] 75% tests pass
- [ ] 100% tests pass! 🎉🎉🎉
- [ ] Understand the algorithm deeply
- [ ] Can explain to someone else
- [ ] Built an extension
- [ ] Completed project!

**Reward yourself:**
- Share progress on social media
- Tell a friend what you learned
- Take yourself out for coffee
- Start next project with confidence!

---

## 🚀 Next Steps After Completing

### After Each Project:

1. **Solidify Understanding**
   - Write a blog post explaining it
   - Create a presentation
   - Explain to friend/rubber duck

2. **Compare Implementations**
   - Look at PyTorch source code
   - Check TensorFlow implementation
   - Read original paper

3. **Test Yourself**
   - Implement from memory (no looking!)
   - Answer: How does X work?
   - Answer: When would Y fail?

### After All Projects:

**Level Up:**
1. **Add Backpropagation**
   - Implement gradient computation
   - Add backward pass to all layers
   - Understand how gradients flow

2. **Add Training Loop**
   - Load real datasets (MNIST, CIFAR-10)
   - Implement loss functions
   - Add optimizers (SGD, Adam)

3. **Combine Architectures**
   - CNN + RL (DQN for Atari)
   - CNN + Transformer (Vision Transformer)
   - RL + Transformer (Decision Transformer)

**Read Classic Papers:**
- CNN: "ImageNet Classification with Deep CNNs" (AlexNet, 2012)
- LSTM: "Long Short-Term Memory" (Hochreiter, 1997)
- Transformer: "Attention Is All You Need" (Vaswani, 2017)
- RL: "Playing Atari with Deep RL" (Mnih, 2013)

**Build Real Projects:**
- Image classifier (CNN)
- Chatbot (Transformer)
- Game agent (RL)
- Text generator (LSTM or Transformer)

---

## 🎮 Command Reference

### Essential Commands

```bash
# Build from scratch
mkdir build && cd build
cmake ..
make

# Rebuild after changes
make

# Run all tests
./rl_tests

# Run specific test
./rl_tests --gtest_filter="GridWorldTest.Reset"

# Run tests matching pattern
./rl_tests --gtest_filter="*QValue*"

# Clean and rebuild
rm -rf build
mkdir build && cd build
cmake .. && make

# Run demo program
./rl_demo

# List all tests
./rl_tests --gtest_list_tests
```

### Debugging Commands

```bash
# Compile with debug symbols
cmake -DCMAKE_BUILD_TYPE=Debug ..

# Run with gdb
gdb ./rl_tests
(gdb) run
(gdb) backtrace

# Check for memory leaks (macOS)
leaks -atExit -- ./rl_tests

# Verbose test output
./rl_tests --gtest_verbose
```

---

## 💡 Final Advice

### Remember This Quote:

> **"I hear and I forget. I see and I remember. I do and I understand."**
> — Confucius

**You're not just coding - you're building intuition.**

### Key Mindsets:

1. **Struggle = Learning**
   - If it's easy, you're not learning
   - Bugs are feedback, not failures
   - Confusion means growth is happening

2. **Small Steps Compound**
   - One function today
   - One project this week
   - Expert in months

3. **Process Over Product**
   - The journey matters more than destination
   - Understanding > passing tests
   - Learning > finishing fast

4. **Ask for Help**
   - Read documentation
   - Search error messages
   - Ask on forums/Discord
   - Explain problem to rubber duck

### You're Implementing Real AI!

These algorithms power:
- 🎮 AlphaGo (RL)
- 📸 Face recognition (CNN)
- 🗣️ Siri/Alexa (RNN/LSTM)
- 💬 ChatGPT (Transformer)

**That's incredibly cool!** 🚀

---

## 🎯 Ready to Start?

**Your next commands:**

```bash
# Navigate to project directory
cd /Users/alfredguan/workspace/ml

# Pick a project (RL recommended for beginners)
cd rl

# Build
mkdir build && cd build
cmake .. && make

# See what needs implementing
./rl_tests

# Open source file
open ../src/grid_world.cpp

# Implement first TODO
# Save, then:
make && ./rl_tests

# Repeat until all tests pass!
```

**Pro tip:** Keep this guide open while coding. Refer back to:
- Implementation order (Section: "Step 1: Pick the Simplest Function")
- Debug strategies (Section: "Debugging Guide")
- Project-specific tips (Section: "Project-Specific Tips")

---

## 📖 Additional Resources

**In this repository:**
- `README.md` - Project overview
- `COMPARISON.md` - Detailed architecture comparison
- `rl/README.md` - RL concepts and formulas
- `cnn/README.md` - CNN architecture details
- (etc for other projects)

**External resources:**
- **YouTube:** 3Blue1Brown (Neural Networks series)
- **Course:** Stanford CS231n (CNN)
- **Course:** Stanford CS224n (NLP/Transformer)
- **Book:** "Reinforcement Learning" by Sutton & Barto (free PDF)
- **Website:** distill.pub (visual explanations)

---

**Good luck! You've got this!** 💪

*Remember: Every expert was once a beginner. You're building real AI systems from scratch. That's amazing!*

**Now go make those tests pass!** 🎉
