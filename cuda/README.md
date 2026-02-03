# CUDA Programming Project

Learn GPU programming with CUDA for high-performance ML operations.

## What You'll Implement

### Core Concepts

1. **CUDA Basics** - Kernels, threads, blocks, grids
2. **Memory Management** - Host/device memory, transfers
3. **Vector Operations** - Parallel element-wise operations
4. **Matrix Operations** - Matrix multiplication, transpose
5. **Optimization** - Shared memory, coalescing, tiling

## Key CUDA Concepts

### Thread Hierarchy

```
Grid
├── Block (0,0)
│   ├── Thread (0,0)
│   ├── Thread (0,1)
│   └── ...
├── Block (0,1)
└── ...

Indexing:
- blockIdx: Which block am I in?
- threadIdx: Which thread within block?
- blockDim: How many threads per block?

Global thread ID:
int tid = blockIdx.x * blockDim.x + threadIdx.x;
```

### Memory Hierarchy

```
Global Memory (slow, large)
↑ cudaMemcpy
Host Memory

Within GPU:
- Global Memory: Slow, large (GBs)
- Shared Memory: Fast, small (KBs), per-block
- Registers: Fastest, tiny, per-thread
```

### Typical Kernel Pattern

```cpp
__global__ void myKernel(float* data, int n) {
    // 1. Compute thread ID
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. Check bounds
    if (tid < n) {
        // 3. Do work
        data[tid] = data[tid] * 2.0f;
    }
}

// Launch kernel
int threads = 256;
int blocks = (n + threads - 1) / threads;
myKernel<<<blocks, threads>>>(d_data, n);
```

## Implementation Order

### Phase 1: CUDA Basics (Start Here)
1. **cuda_utils.cpp** - Device query, error checking
2. **vectorAdd kernel** - Simplest parallel operation
3. **vectorScale kernel** - Practice thread indexing

### Phase 2: Reductions
4. **vectorDot** - Parallel reduction (harder!)
5. **vectorNorm** - Similar to dot product

### Phase 3: Matrix Operations
6. **matrixAdd** - 2D indexing
7. **matrixTranspose** - 2D with memory patterns
8. **matrixMultiply (naive)** - Basic matrix multiply
9. **matrixMultiplyTiled** - Optimized with shared memory

## Vector Addition Example

**Kernel:**
```cpp
__global__ void vectorAddKernel(const float* a, const float* b,
                                float* c, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}
```

**Host code:**
```cpp
void vectorAdd(const float* h_a, const float* h_b, float* h_c, int n) {
    // 1. Allocate device memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, n * sizeof(float));
    cudaMalloc(&d_b, n * sizeof(float));
    cudaMalloc(&d_c, n * sizeof(float));

    // 2. Copy host -> device
    cudaMemcpy(d_a, h_a, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, n * sizeof(float), cudaMemcpyHostToDevice);

    // 3. Launch kernel
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    vectorAddKernel<<<blocks, threads>>>(d_a, d_b, d_c, n);

    // 4. Copy device -> host
    cudaMemcpy(h_c, d_c, n * sizeof(float), cudaMemcpyDeviceToHost);

    // 5. Free device memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
}
```

## Requirements

- NVIDIA GPU (GTX 10 series or newer recommended)
- CUDA Toolkit (11.0+)
- CMake 3.18+

### Install CUDA Toolkit

**Linux:**
```bash
# Ubuntu/Debian
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-ubuntu2004.pin
sudo mv cuda-ubuntu2004.pin /etc/apt/preferences.d/cuda-repository-pin-600
sudo apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/7fa2af80.pub
sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /"
sudo apt-get update
sudo apt-get -y install cuda
```

**Windows:**
- Download CUDA Toolkit from NVIDIA website
- Run installer

**macOS:**
- CUDA not supported on modern Macs (Apple Silicon)
- Use Linux VM or cloud GPU (Google Colab, AWS)

## Build & Test

```bash
cd cuda
mkdir build && cd build
cmake ..
make
./cuda_tests
```

## Performance Tips

### Memory Coalescing
```cpp
// Good: Consecutive threads access consecutive memory
for (int tid = 0; tid < n; tid++) {
    data[tid] = ...;  // Coalesced
}

// Bad: Strided access
for (int tid = 0; tid < n; tid++) {
    data[tid * stride] = ...;  // Not coalesced
}
```

### Shared Memory
```cpp
__global__ void tiledKernel() {
    // Shared memory: fast, per-block
    __shared__ float tile[TILE_SIZE][TILE_SIZE];

    // Load into shared memory
    tile[threadIdx.y][threadIdx.x] = global_data[...];
    __syncthreads();  // Wait for all threads

    // Use shared memory (fast!)
    result += tile[...][...];
}
```

### Occupancy
- More threads = better GPU utilization
- But limited by resources (registers, shared memory)
- Use `cudaOccupancyMaxPotentialBlockSize()` to find optimal size

## Common Issues

**Error: out of memory**
- Check array sizes
- Free device memory properly
- Use `nvidia-smi` to monitor GPU memory

**Kernel launch failure**
- Check grid/block dimensions (max 1024 threads per block)
- Use CUDA_CHECK macro
- Check for race conditions

**Wrong results**
- Missing `__syncthreads()` in shared memory code
- Race conditions (multiple threads writing same location)
- Integer overflow in indexing

## Speedup Example

**CPU (sequential):**
```
Vector addition (1M elements): 5 ms
Matrix multiply (1024x1024): 2000 ms
```

**GPU (parallel):**
```
Vector addition (1M elements): 0.1 ms (50x faster!)
Matrix multiply (1024x1024): 20 ms (100x faster!)
```

## Applications

- Deep learning training (PyTorch, TensorFlow use CUDA)
- Scientific computing
- Image/video processing
- Physics simulations
- Cryptography

## Next Steps

After completing:
1. Implement convolution for CNNs
2. Add reduction primitives (sum, max, min)
3. Implement softmax and other activations
4. Create end-to-end neural network layer on GPU

Good luck! 🚀
