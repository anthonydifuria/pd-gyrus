# Fixed vs Live Kernel Mode

This document describes the two operating modes of Gyrus's convolution engine.

## Overview

Gyrus supports two fundamentally different modes of operation:

1. **Fixed Kernel Mode**: The kernel (impulse response) is preloaded from a file and remains static
2. **Live Kernel Mode**: The kernel arrives in real-time as an audio stream

These modes have different requirements, constraints, and use cases.

---

## Fixed Kernel Mode

### Description

The kernel is loaded once from a file (WAV, AIFF) and remains unchanged during processing. This is the traditional convolution reverb mode.

### Characteristics

- **Kernel is complete**: Available in full before processing starts
- **Static partitioning**: Partition plan is computed once and never changes
- **Pre-computation**: FFT of each partition can be computed at load time
- **Predictable performance**: CPU usage is constant after initialization

### Workflow

```
1. Load kernel from file
2. Compute partitioning plan
3. Pre-compute FFT of each partition
4. For each audio block:
   a. FFT input block
   b. Multiply with pre-computed partition FFTs
   c. IFFT result
   d. Overlap-add to output
```

### Use Cases

- Convolution reverb (room simulation)
- Cabinet simulation (guitar amps)
- Speaker emulation
- Any effect based on a fixed impulse response

### Implementation Status

✅ Supported by the core engine (`OverlapAddConvolutionEngine`).
✅ In the Pure Data external (`gyrus.conv~`, file mode): a bang opens a file dialog to choose a WAV file; the built-in kernel is used until one is chosen.

---

## Live Kernel Mode

### Description

The kernel arrives in real-time as an audio stream (e.g., from a microphone or another Pd object). The kernel changes continuously during processing.

### Characteristics

- **Kernel is incomplete**: Only the most recent samples are available
- **Dynamic partitioning**: Partition plan must adapt as kernel grows
- **No pre-computation**: FFT must be computed on-the-fly
- **Variable performance**: CPU usage fluctuates with kernel changes

### Sub-modes

#### Rolling Window Mode

Only the most recent N seconds of the kernel are used. Older samples are discarded.

```
Time: t0        t1        t2        t3
      |---------|---------|---------|
      [kernel samples]
                [kernel samples]
                          [kernel samples]
```

**Characteristics:**
- Fixed memory usage
- Kernel "slides" through time
- Useful for time-varying effects

#### Accumulation Mode

The kernel grows continuously. New samples are appended to the end.

```
Time: t0        t1        t2        t3
      |---------|---------|---------|
      [kernel]
      [kernel + new]
      [kernel + new + more]
```

**Characteristics:**
- Memory grows over time
- Requires partition management (remove old partitions?)
- Useful for granular synthesis, evolving textures

#### Block Update Mode

The kernel is updated in blocks (e.g., every 1024 samples). Between updates, the kernel is static.

```
Time: t0        t1        t2        t3
      |---------|---------|---------|
      [kernel block 1]
      [kernel block 2]
      [kernel block 3]
```

**Characteristics:**
- Hybrid approach
- Allows pre-computation between updates
- Useful for morphing between IRs

### Challenges

1. **Partition management**: When the kernel changes, what happens to existing partitions?
   - Option A: Recompute all partitions (expensive)
   - Option B: Update only affected partitions (complex)
   - Option C: Crossfade between old and new (smooth but adds latency)

2. **Continuity**: How to avoid clicks/glitches when partitions change?
   - Crossfade between old and new convolution output
   - Ensure phase coherence

3. **Memory management**: How to handle growing kernels?
   - Circular buffer for rolling window
   - Partition eviction for accumulation mode

### Use Cases

- Granular convolution synthesis
- Time-varying spatial effects
- Live convolution with microphone input as IR
- Algorithmic composition
- Experimental sound design

### Implementation Status

✅ Rolling Window Mode: `LiveKernelConvolutionEngine` in the core, and `stream` mode of `gyrus.conv~` (kernel signal at the second inlet). Implemented in the simplest way: no crossfade, the kernel changes at every block, and the partitions are the blocks of the kernel stream, so the spectrum of each block is computed once and reused for as long as it stays in the window.
⬜ Planned for v0.3.0 (Accumulation Mode)
⬜ Planned for v0.4.0 (Block Update Mode)

---

## Architectural Implications

### PartitionStrategy Interface

The `PartitionStrategy` interface must support both modes:

**Fixed Mode:**
```cpp
PartitionPlan buildPlan(const PartitionConfig& config);
```

**Live Mode:**
```cpp
// Initial plan for current kernel size
PartitionPlan buildInitialPlan(const PartitionConfig& config);

// Update plan when kernel grows
void updatePlan(PartitionPlan& plan, size_t newKernelSize);

// Remove oldest partition (for rolling window)
void removeOldestPartition(PartitionPlan& plan);
```

### ConvolutionEngine

The `ConvolutionEngine` must:
- Detect which mode is active
- Manage partition buffers differently
- Handle crossfading for live mode
- Optimize for the specific mode

### Buffer Management

**Fixed Mode:**
- All partition buffers allocated at initialization
- No dynamic allocation during processing

**Live Mode:**
- Dynamic buffer allocation/deallocation
- Circular buffers for rolling window
- Memory pool to avoid allocation during audio thread

---

## Decision Points

### Question 1: Should we use a single interface or two separate interfaces?

**Option A: Single interface with mode flag**
```cpp
struct PartitionConfig {
    bool isLiveKernel;
    // ...
};
```

**Option B: Two separate interfaces**
```cpp
class StaticPartitionStrategy { ... };
class LivePartitionStrategy { ... };
```

**Decision:** Option B (separate interfaces)
- Cleaner separation of concerns
- Avoids methods that don't make sense for a mode
- Easier to optimize for each case

### Question 2: How to handle partition updates in live mode?

**Option A: Recompute all partitions**
- Simple but expensive
- Causes glitches

**Option B: Update only affected partitions**
- Complex but efficient
- Requires careful bookkeeping

**Option C: Crossfade between old and new**
- Smooth transitions
- Adds latency
- More CPU usage

**Decision:** Option C (crossfade) for v0.2.0, then optimize with Option B in v0.3.0

**What was built first:** the rolling window of `LiveKernelConvolutionEngine` needs none of the three. Its partitions are the blocks of the kernel stream, so a change of the kernel is just a new block entering the window and the oldest one leaving it: no partition is recomputed (each block is transformed once) and no crossfade is used. Crossfading remains an option for the other live modes.

---

## References

- Pure Data externals: [liveconv~], [convolve~]
- Research papers on time-varying convolution
- Max/MSP [convolve~] object documentation