# Architecture Decisions

A short log of the decisions that shape the code. Each entry says what was decided and why. New decisions go at the end.

## ADR-001: Keep the DSP core independent of the host

**Decision.** All DSP lives in `core/` and knows nothing about Pure Data. Host integration lives in `externals/`.

**Why.** The core can be unit-tested without audio hardware or a Pd installation, reused in other hosts, and is not affected by changes to the Pd API.

## ADR-002: Abstract interfaces for the parts that may change

**Decision.** `FFTWrapper`, `PartitionStrategy` and `ConvolutionEngine` are abstract classes.

**Why.** FFT backends, partitioning strategies and convolution methods are expected to be swapped or extended (see the roadmap) without touching the rest of the code.

## ADR-003: Dependencies come from CMake `FetchContent`; KissFFT is static

**Decision.** Catch2, KissFFT and the Pure Data headers are downloaded at configure time (shallow clones of pinned tags). KissFFT is built as a static library.

**Why.** Nobody has to install anything by hand. Linking KissFFT statically makes the Pure Data external a single self-contained file: with KissFFT's default shared build the external depended on a `libkissfft-float` shared object that only existed in the build directory.

## ADR-004: Partition length equals the block size; one FFT per block

**Decision.** `UniformPartitioning` cuts the kernel into partitions of exactly one block, and `OverlapAddConvolutionEngine` keeps the spectra of the last `P` input blocks in a frequency-domain delay line (see [convolution_engine.md](../algorithms/convolution_engine.md)).

**Why.**
- Partitions that line up with block boundaries let the engine sum all products in the frequency domain: 2 FFTs per block instead of `2P`. For a kernel of 24000 samples and 64-sample blocks that is 2 instead of 750.
- The first version rounded the partition length up to a power of two. That breaks the alignment whenever the block size is not a power of two, and it could corrupt memory.
- Any block size is supported; only the FFT size is rounded up to a power of two.

**Consequence.** The cost per block still grows linearly with the number of partitions. Very long kernels need non-uniform partitioning (planned for v0.2.0).

## ADR-005: Nothing in the audio path may allocate, lock or throw into the host

**Decision.** `initialize()` allocates everything and `process()` only uses preallocated buffers. The Pure Data perform routine catches every exception and falls back to passing the signal through.

**Why.** Allocation, locks, and exceptions unwinding through C frames can cause dropouts or crash the host. Errors that can only come from misuse (wrong block size, engine not initialized) are exceptions in the core, but the host layer must never let them escape.

## ADR-006: Optimized build by default

**Decision.** The root `CMakeLists.txt` sets `CMAKE_BUILD_TYPE` to `Release` when the user does not choose one.

**Why.** With no build type, Makefile and Ninja generators compile without any optimization flag, and `cmake --build --config Release` (what the CI runs) has no effect with those generators. Measured on one ARM64 Linux virtual machine for a kernel of 24000 samples (0.5 s at 48 kHz) and 64-sample blocks (a budget of 1.33 ms): the first version of the engine needed 1.9 ms per block without optimization, more than the whole budget, and 0.26 ms with `-O3`. The current engine needs 0.20 ms and 0.011 ms. The default is still worth having, because it makes the current engine about 18 times faster.

## ADR-007: The default kernel of `gyrus.conv~` is normalized to unit L1 norm

**Status.** Superseded by ADR-009.

**Decision.** The built-in exponential decay is scaled so that the sum of its absolute values is 1.

**Why.** The L1 norm of a kernel is its worst-case gain, so with a norm of 1 the output peak can never exceed the input peak. The unscaled kernel had a gain of about 2000 (66 dB) at 0 Hz and about 76 (38 dB) at 100 Hz, so ordinary signals clipped hard.

**Consequence.** A long kernel normalized this way is quiet in practice: the built-in one attenuates a 100 Hz sine by about 28 dB. In Pd, add a `[*~]` after the object to raise the level. Kernels loaded from files will need their own normalization policy. In practice this was too quiet to be useful (see ADR-009).

## ADR-008: The Pure Data object holds no C++ members directly

**Decision.** `t_gyrus_conv` is a plain struct that holds a pointer to a heap-allocated `GyrusConvState`.

**Why.** Pd allocates objects as zeroed memory and never runs C++ constructors or destructors, so members such as `std::unique_ptr` or `std::vector` would only work by accident.

## ADR-009: The default kernel is a decaying-noise reverb tail with unit energy, built for the sample rate

**Decision.** `gyrus::makeDefaultKernel(sampleRate)` returns one second of white noise under an exponential envelope that falls by 60 dB in 0.8 s (a synthetic reverb tail), scaled so that the sum of its squared samples is 1. `gyrus.conv~` builds it in its `dsp` method with the sample rate of the patch, and builds it again whenever the sample rate or the block size changes.

**Why.**
- **It must last at least 0.5 s at every sample rate.** The first default kernel had a fixed number of samples (24000), which is 0.5 s at 48 kHz but only 0.25 s at 96 kHz. A kernel specified in seconds and built for the real sample rate is never shorter than requested, and a unit test checks it from 8 kHz to 192 kHz. The default lasts a full second, twice the minimum, so that the tail is clearly audible.
- **The old kernel was nearly inaudible.** An exponential decay made only of positive samples is a low-pass filter with a cutoff of about 4 Hz. Scaled to unit L1 norm (ADR-007) it attenuated a 1 kHz tone by 48 dB, and the median gain across the audible band was -68 dB. Noise under a decaying envelope has a flat spectrum on average, like a real reverb tail.
- **Unit energy keeps the loudness.** White noise comes out at the level it went in (measured: 0.0 dB), and the power gain averages 0 dB across the audible band. This is a common way to normalize reverb impulse responses.

**Consequence.**
- As with any noise kernel the gain differs from frequency to frequency. Across 20 Hz to 20 kHz the median is -1.5 dB, 5% of the band is below -12.8 dB, 5% is above +4.7 dB and the largest peak is +10 dB.
- A loud input can therefore clip at the output of the patch: full-scale white noise comes out with peaks of about 2.7. Lower the level before the object, for example with `[*~ 0.1]` after `[noise~]`.
- The guarantee of ADR-007 (the output is never louder than the input) is gone. `normalizeKernelL1()` is still available for kernels that need it.
- The one-second kernel is cheap: 1.6% of the time budget at 48 kHz with 64-sample blocks, 6% at 96 kHz.
