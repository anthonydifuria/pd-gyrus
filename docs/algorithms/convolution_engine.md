# Convolution Engine

This document explains how `OverlapAddConvolutionEngine` convolves a live input stream with a kernel (an impulse response), and why it is built this way.

## The problem

Convolving a stream `x` with a kernel `h` of `K` samples costs `K` multiplications per output sample when done directly. For a 0.5 s kernel at 48 kHz (`K = 24000`) that is 24000 multiply-adds for every sample, about 1.15 billion per second: too much for real time.

FFT-based convolution is much cheaper, but transforming the whole kernel at once needs the whole input first, so the latency would be as long as the kernel. **Partitioned convolution** removes that latency: the kernel is cut into short pieces and the input is processed block by block.

## Uniform partitioning

Let `B` be the block size of the host. Then:

1. The kernel is split into `P = ceil(K / B)` partitions `h_0 ... h_{P-1}`, each `B` samples long (the last one may be shorter): `h_p[j] = h[p*B + j]`.
2. The input stream is cut into blocks `x_n` of `B` samples.
3. Output block `y_n` is the sum of every recent input block convolved with the matching partition:

       y_n = sum over p = 0..P-1 of ( x_{n-p} * h_p )

   Block `n-p` arrived `p` blocks (`p*B` samples) ago, which is exactly the offset of partition `p` inside the kernel.

Each `x_{n-p} * h_p` is the convolution of two signals of `B` samples, so it is `2B - 1` samples long. Its first `B` samples belong to output block `n`; the other `B - 1` samples spill into block `n+1`. Adding that spill to the next block is the **overlap-add** step.

## FFT size

The linear convolution of two `B`-sample signals has `2B - 1` samples. To compute it with FFTs without wrap-around, the FFT must be at least that long. `UniformPartitioning` chooses the smallest power of two that is `>= 2B - 1`, and at least 4. For `B = 64` that is 128. The input block and the kernel partition are zero-padded to that size.

Block sizes that are not powers of two (for example 100 or 441) work as well: the partition length is simply `B` and only the FFT size is rounded up.

## Frequency-domain delay line

Convolving every partition separately would need `2P` FFTs per block. Two facts avoid that:

- The spectrum of block `n-p` was already computed `p` blocks ago. The engine keeps the spectra of the last `P` blocks in a ring buffer, the **frequency-domain delay line** (FDL), so each input block is transformed only **once**.
- The FFT is linear, so the products can be summed in the frequency domain and transformed back **once**.

For every block, `process()` does the following:

1. Zero-pad the new block to the FFT size, transform it, and store its spectrum in the FDL, replacing the oldest slot.
2. For each partition `p`, multiply the stored spectrum of block `n-p` by the pre-computed spectrum of `h_p` and add the result to an accumulator.
3. Inverse-transform the accumulator.
4. Output the first `B` samples plus the tail saved from the previous call, and save the next `B` samples as the new tail.

| | FFTs per block | Complex multiply-adds per block |
|---|---|---|
| One FFT pair per partition (first version) | `2P` | `P * (N/2 + 1)` |
| Frequency-domain delay line | `2` | `P * (N/2 + 1)` |

For a kernel of 24000 samples (0.5 s at 48 kHz) and `B = 64` (so `P = 375` and `N = 128`) this is 2 FFTs per block instead of 750.

## Measured cost

Mean time of one `process()` call for a kernel of 24000 samples (0.5 s at 48 kHz) and 64-sample blocks, measured on one ARM64 Linux virtual machine. The time budget is the duration of the block: 1.33 ms for 64 samples at 48 kHz.

| Build | First version | Current engine |
|---|---|---|
| Optimized (`-O3`) | 0.26 ms | 0.011 ms |
| No optimization | 1.9 ms | 0.20 ms |

Absolute numbers depend on the machine; the ratios are what matters. The number of complex multiply-adds per block is between `K` and `2K` (the lower figure for power-of-two block sizes), so the cost hardly depends on the block size: 128-sample blocks measured the same as 64-sample blocks.

The default kernel of `gyrus.conv~` is twice as long (1 s, so 48000 samples at 48 kHz). With 64-sample blocks it needs about 0.021 ms per block at 48 kHz (1.6% of the budget), 0.042 ms at 96 kHz (6%) and 0.082 ms at 192 kHz (25%). With 512-sample blocks it stays below 1% up to 96 kHz. Building the kernel and initializing the engine, which happens when DSP starts or the sample rate changes, takes about 0.5 ms at 48 kHz and 2 ms at 192 kHz.

## Latency

The engine adds none of its own. It computes the exact causal convolution `y[t] = sum over k of h[k] * x[t-k]`, so a unit impulse at the input produces the first kernel sample at the output in the same block.

## Real-time safety

- Every buffer is allocated in `initialize()`. `process()` allocates nothing, takes no locks and makes no system calls.
- FFT sizes are powers of two, so KissFFT stays on its fixed radix-2/4 butterflies, which do not allocate either.
- `process()` may run in place (input and output are the same buffer): the whole input block is copied before any output is written.
- `process()` throws only when it is misused (wrong block size, null pointers, engine not initialized). A host must not let these exceptions escape; the Pure Data external catches them.

## Numerical accuracy

Everything is computed in single precision. The unit tests compare the engine with a direct convolution in double precision and require the error, relative to the peak of the output, to stay below `1e-5`; in practice it is much smaller. The comparison covers kernels of 1 to 24000 samples and block sizes from 1 to 1000, including the tail after the input ends.

## Limitations

- One kernel and one channel.
- Uniform partitioning only. With a very long kernel and a small block, the cost per block grows with the number of partitions; non-uniform partitioning (see [partitioning_strategies.md](partitioning_strategies.md)) is planned for that case.
- Changing the kernel or the block size means calling `initialize()` again, which allocates and is not real-time safe. Seamless kernel replacement is on the roadmap.

## References

- Gardner, W. G. (1995). "Efficient Convolution without Input-Output Delay". *Journal of the Audio Engineering Society*, 43(3).
- Wefers, F. (2015). *Partitioned Convolution Algorithms for Real-Time Auralization*. PhD thesis, RWTH Aachen University.
