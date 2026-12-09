# Partitioning Strategies

This document describes the four partitioning strategies planned for Gyrus. Only the uniform strategy is implemented so far.

## Overview

Partitioning is the process of dividing a kernel (impulse response) into smaller segments that can be processed efficiently using FFT-based convolution. The choice of partitioning strategy affects:

- **Latency**: smaller partitions = lower latency but more FFT operations
- **CPU usage**: larger partitions = fewer FFT operations but higher latency
- **Memory**: each partition requires its own FFT buffer
- **Real-time performance**: the strategy must balance these trade-offs

## Strategy 1: Uniform Partitioning

All partitions have the same size: exactly one block.

**Status:** implemented (`UniformPartitioning`).

**Example:**
```
Kernel size: 32768 samples
Block size: 512 samples
Partition size: 512 samples (= block size)
FFT size: 1024 samples

Partitions: 64 partitions: [0-512], [512-1024], ..., [32256-32768]
```

**Characteristics:**
- Simple to implement
- Predictable CPU usage
- Fixed latency
- Most common approach in commercial convolution reverbs

**Use cases:**
- Fixed kernel mode (preloaded IRs)
- When consistent latency is required

---

## Strategy 2: Progressive Partitioning

Partitions grow from small to large.

**Status:** planned for v0.2.0.

**Example:**
```
Kernel size: 32768 samples
Block size: 512 samples

Partitions:
- [0-512]      (512 samples)
- [512-1536]   (1024 samples)
- [1536-3584]  (2048 samples)
- [3584-7680]  (4096 samples)
- [7680-32768] (8192 samples)
```

**Characteristics:**
- Lower latency for early reflections
- Higher CPU usage initially, lower later
- Better for percussive sounds
- More complex to implement

**Use cases:**
- When early reflections are critical
- Percussive source material
- Real-time convolution with short attack sounds

---

## Strategy 3: Regressive Partitioning

Partitions shrink from large to small.

**Status:** planned for v0.2.0 (experimental).

**Example:**
```
Kernel size: 32768 samples
Block size: 512 samples

Partitions:
- [0-8192]      (8192 samples)
- [8192-16384]  (4096 samples)
- [16384-20480] (2048 samples)
- [20480-22528] (1024 samples)
- [22528-32768] (512 samples)
```

**Characteristics:**
- Lower latency for late reflections
- Higher CPU usage at the end
- Experimental approach
- Useful for specific artistic effects

**Use cases:**
- Experimental sound design
- When late reflections need precise timing
- Reverse convolution effects

---

## Strategy 4: Random Partitioning

Partition sizes are random but always powers of 2.

**Status:** planned for v0.4.0.

**Example:**
```
Kernel size: 32768 samples
Block size: 512 samples
Seed: 42

Partitions:
- [0-1024]      (1024 samples)
- [1024-2048]   (1024 samples)
- [2048-4096]   (2048 samples)
- [4096-4608]   (512 samples)
- [4608-8704]   (4096 samples)
- [8704-32768]  (8192 samples)
```

**Characteristics:**
- Unpredictable CPU usage
- Can create interesting artifacts
- Reproducible with seed
- Experimental/research-oriented

**Use cases:**
- Algorithmic composition
- Glitch effects
- Research on non-uniform partitioning
- Creative sound design

---

## Implementation Notes

All strategies must:
1. Cover the entire kernel without gaps or overlaps
2. Use FFT sizes that are powers of 2
3. Respect the minimum partition size (block size)
4. Be deterministic (same config → same plan)

The `PartitionStrategy` interface provides a common API for all strategies, allowing the `ConvolutionEngine` to work with any strategy without modification.

---

## References

- Gardner, W. G. (1995). "Efficient Convolution without Input-Output Delay". Journal of the Audio Engineering Society, 43(3)
- Impulse Response Working Group papers on partitioned convolution
- Pure Data externals: [rev2~], [convolve~]