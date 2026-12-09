# Gyrus Architecture

This document describes the repository structure and the purpose of each component.

## Overview

Gyrus follows a **layered architecture** with clear separation of concerns:

1. **Core DSP Library** (`core/`) - Platform-independent audio processing engine
2. **Host Integration** (`externals/`) - Pure Data and PlugData wrappers
3. **Tests** (`tests/`) - Automated DSP verification
4. **Documentation** (`docs/`) - Technical documentation and design decisions
5. **Build System** (`CMakeLists.txt`) - Cross-platform compilation

## Repository Structure

```text
pd-gyrus/
├── .clang-format              # Code formatting rules
├── .gitignore                 # Git ignore rules
├── CMakeLists.txt             # Root CMake configuration
├── README.md                  # Project overview and quick start
├── ROADMAP.md                 # Development milestones and task tracking
├── ARCHITECTURE.md            # This file
│
├── core/                      # DSP Core Library (platform-independent)
│   ├── CMakeLists.txt         # Core library build configuration
│   ├── include/
│   │   └── gyrus/
│   │       ├── version.h      # Version information interface
│   │       ├── convolution/
│   │       │   ├── ConvolutionEngine.h            # Abstract convolution engine interface
│   │       │   ├── OverlapAddConvolutionEngine.h  # Partitioned FFT convolution (frequency-domain delay line)
│   │       │   └── LiveKernelConvolutionEngine.h  # Same, with the kernel taken from a live audio stream
│   │       ├── fft/
│   │       │   ├── FFTWrapper.h           # Abstract FFT interface
│   │       │   └── KissFFTWrapper.h       # KissFFT implementation wrapper
│   │       ├── io/
│   │       │   └── WavReader.h            # WAV file reader (first channel as floats)
│   │       ├── kernel/
│   │       │   ├── KernelUtils.h          # Kernel helpers (default reverb kernel, normalization)
│   │       │   └── Resampler.h            # Sample rate conversion of a kernel
│   │       └── partitioning/
│   │           ├── PartitionConfig.h      # Configuration for partition planning
│   │           ├── PartitionPlan.h        # Partition plan data structure
│   │           ├── PartitionStrategy.h    # Abstract partitioning strategy interface
│   │           └── UniformPartitioning.h  # Uniform partitioning implementation
│   └── src/
│       ├── version.cpp        # Version implementation
│       ├── convolution/
│       │   ├── OverlapAddConvolutionEngine.cpp  # Convolution engine implementation
│       │   └── LiveKernelConvolutionEngine.cpp  # Live kernel convolution engine implementation
│       ├── fft/
│       │   └── KissFFTWrapper.cpp         # KissFFT implementation
│       ├── io/
│       │   └── WavReader.cpp              # WAV reader implementation
│       ├── kernel/
│       │   ├── KernelUtils.cpp            # Kernel helper implementations
│       │   └── Resampler.cpp              # Resampler implementation
│       └── partitioning/
│           ├── PartitionPlan.cpp          # PartitionPlan validation
│           └── UniformPartitioning.cpp    # Uniform partitioning implementation
│
├── externals/                 # Host integration
│   └── puredata/
│       ├── CMakeLists.txt     # External build configuration
│       └── gyrus_conv.cpp     # Pure Data external gyrus.conv~
│
├── examples/                  # Ready-to-open Pure Data patches
│   └── test_gyrus_conv.pd     # Beep through gyrus.conv~ (default kernel, file dialog, live kernel)
│
├── tests/                     # DSP test suite
│   ├── CMakeLists.txt         # Test build configuration
│   ├── test_helpers.h         # Shared helpers (noise generator, reference convolution)
│   ├── test_version.cpp       # Version string tests
│   ├── test_fft.cpp           # FFT round-trip, spectrum and error-handling tests
│   ├── test_kernel_utils.cpp  # Kernel helper and normalization tests
│   ├── test_partition_plan.cpp # PartitionPlan validation tests
│   ├── test_uniform_partitioning.cpp # UniformPartitioning tests
│   ├── test_convolution_engine.cpp   # Basic convolution engine tests
│   ├── test_convolution_accuracy.cpp # Engine vs direct convolution, odd block sizes
│   ├── test_convolution_contract.cpp # Error handling, in-place use, reset, re-initialization
│   ├── test_live_kernel_convolution.cpp # Live kernel engine vs direct computation, contract
│   ├── test_wav_reader.cpp    # WAV reader tests
│   └── test_resampler.cpp     # Resampler tests
│
├── delete/                    # Parked code (gyrus.conv2~, gyrus.cnet~, their engines, tests and
│                              # examples) - not built; to be removed or brought back later
│
├── docs/                      # Technical documentation
│   ├── algorithms/            # DSP algorithm explanations
│   │   ├── partitioning_strategies.md
│   │   ├── convolution_engine.md
│   │   └── deconvolution.md   # Design notes (not implemented yet)
│   ├── design/                # Design decisions and architecture discussions
│   │   ├── fixed_vs_live_kernel.md
│   │   ├── fft_wrapper_design.md
│   │   └── architecture_decisions.md
│   └── api/                   # API documentation (future)
│
└── scripts/                   # Development utilities
    ├── format.sh              # Code formatting script (--check only verifies)
    └── build_and_test.sh      # Local configure, build and test script
```

## Component Descriptions

### Core Library (`core/`)

The **heart of Gyrus**. Contains all DSP algorithms, completely independent from Pure Data or any host environment.

**Design principles:**
- No external dependencies except FFT library (KissFFT via FetchContent)
- Abstract interfaces for all major components (FFT, partitioning, convolution)
- Easy to test in isolation
- Can be reused in different contexts (standalone, embedded, other hosts)

**Current components:**

#### FFT Layer (`core/include/gyrus/fft/`)
- **`FFTWrapper.h`** - Abstract interface defining FFT operations (forward, inverse, size calculation)
- **`KissFFTWrapper.h/.cpp`** - Concrete implementation using KissFFT library
- **Why abstract?** Allows swapping FFT backends (KissFFT → FFTW → pffft) without changing the rest of the code

#### Partitioning Layer (`core/include/gyrus/partitioning/`)
- **`PartitionConfig.h`** - Configuration structure (kernel size, block size, sample rate, max partitions)
- **`PartitionPlan.h/.cpp`** - Data structure representing the partitioning plan with validation
- **`PartitionStrategy.h`** - Abstract interface for partitioning strategies
- **`UniformPartitioning.h/.cpp`** - Uniform partitioning: every partition is one block long, any block size is accepted, and the FFT size is the next power of two >= 2 * blockSize - 1
- **Future strategies:** Progressive, Regressive, Random

#### Convolution Layer (`core/include/gyrus/convolution/`)
- **`ConvolutionEngine.h`** - Abstract interface: `initialize()`, `process()`, `reset()`
- **`OverlapAddConvolutionEngine.h/.cpp`** - Uniformly partitioned FFT convolution with a frequency-domain delay line: one forward and one inverse FFT per block, no allocation in `process()`, any block size, in-place use allowed. See `docs/algorithms/convolution_engine.md`.
- **`LiveKernelConvolutionEngine.h/.cpp`** - The same convolution with a kernel that arrives as a second audio stream: the kernel is always the last `windowBlocks` blocks of that stream (rolling window). Both streams are transformed once per block (three FFTs per block in all), no added latency, no allocation in `process()`. It is not a `ConvolutionEngine` because `process()` takes two inputs.

#### I/O and Kernel Utilities
- **`io/WavReader.h/.cpp`** - Reads a WAV file (PCM 8/16/24/32 bit, float 32/64 bit, any number of channels, first channel returned), with a limit on its length.
- **`kernel/Resampler.h/.cpp`** - Converts a kernel to the sample rate of the patch.

#### Kernel Utilities (`core/include/gyrus/kernel/`)
- **`KernelUtils.h/.cpp`** - Kernel generators and normalization. `makeDefaultKernel(sampleRate)` builds the default kernel of `gyrus.conv~`: a synthetic reverb tail (decaying white noise, 1 s long, falling by 60 dB in 0.8 s) with unit energy, so broadband signals keep their loudness. Its duration in seconds is the same at every sample rate and never below 0.5 s. The file also has an exponential decay kernel, L1 normalization (the output can never be louder than the input) and L2 normalization (unit energy).

#### Version (`core/include/gyrus/version.h`)
- Simple version string management
- Currently returns "0.1.0"
- Will be used for runtime version checking in externals

### Externals (`externals/`)

Host integration layer that wraps the core library for use in audio environments.

**Pure Data External (`externals/puredata/`):**
- **`gyrus_conv.cpp`** - Pure Data external `gyrus.conv~`
- Downloads Pure Data headers via FetchContent (no local Pd installation required)
- Cross-platform: generates `.pd_linux`, `.pd_darwin`, `.dll`
- Two inlets (signal to convolve, live kernel) and one signal outlet; creation argument `[window_ms]` (default 1000)
- **File mode** (default) uses `OverlapAddConvolutionEngine`. The kernel starts as the built-in `gyrus::makeDefaultKernel()` (a reverb tail of 1 s at the sample rate of the patch, with unit energy, so the output has about the level of the input). A `bang` opens a file dialog (`pdtk_openpanel`, answering with the `callback` message); the first channel of the WAV file is read with `gyrus::readWavFile` (at most 10 s) and resampled with `gyrus::resampleKernel`.
- **Stream mode** (message `stream`) uses `LiveKernelConvolutionEngine`: the kernel is the last `window_ms` of the signal at the second inlet. Message `file` goes back to file mode.
- Changing mode or file rebuilds the engine in the main thread (Pd runs messages and the audio callback in the same scheduler thread); if that fails, the previous setup is restored
- Re-initializes the engine in its `dsp` method, so it follows the block size and the sample rate of the patch (the kernel is built for that sample rate and reported in the Pd window)
- The audio callback never throws: if the engine is not ready it passes the signal through
- The C++ state lives in a heap-allocated struct, not in the Pd object (Pd does not run constructors)

### Tests (`tests/`)

Automated verification of DSP correctness using **Catch2** framework.

**Current tests:**
- `test_version.cpp` - Verifies version string is valid
- `test_fft.cpp` - FFT round trip, impulse spectrum and invalid size/buffer handling
- `test_kernel_utils.cpp` - Kernel generators and normalization (L1 and L2); the default kernel: at least 0.5 s at every sample rate, unit energy, and the level of white noise through the engine
- `test_partition_plan.cpp` - PartitionPlan validation tests
- `test_uniform_partitioning.cpp` - UniformPartitioning functionality, including odd block sizes
- `test_convolution_engine.cpp` - Basic engine behaviour (identity, delay, gain, reset)
- `test_convolution_accuracy.cpp` - Engine output against a direct double-precision convolution for many kernel and block sizes (including block sizes that are not a power of two)
- `test_convolution_contract.cpp` - Error handling, in-place processing, reset and re-initialization
- `test_live_kernel_convolution.cpp` - Live kernel engine against a direct double-precision computation (several block sizes and windows), a constant kernel stream against a fixed kernel, error handling, in-place processing, reset, non-finite input
- `test_wav_reader.cpp` - WAV formats, truncation and malformed files
- `test_resampler.cpp` - Kernel resampling

**Future tests will cover:**
- Kernel loading and manipulation
- Deconvolution
- Performance benchmarks

### Scripts (`scripts/`)

Development utilities to maintain code quality.

- **`format.sh`** - Runs clang-format on all C++ files to enforce consistent style (`--check` only verifies, like the CI does)
- **`build_and_test.sh`** - Local script: configure, build and run the tests in one command

### Build System

**CMake** handles cross-platform compilation:
- Fetches dependencies automatically (Catch2, KissFFT, Pure Data headers)
- Builds in Release mode unless a build type is given, and links KissFFT statically
- Builds static library `gyrus_core`
- Builds test executable `gyrus_tests`
- Generates platform-specific externals

**CI/CD:** the automatic workflow (build on Linux, macOS and Windows, clang-format check, tests, compiled externals as artifacts) is suspended for now: it was moved to `delete/` and can be put back in `.github/workflows/` when the release process is set up again.

## Future Structure

As the project grows, the structure will expand:

```text
pd-gyrus/
├── core/
│   ├── include/gyrus/
│   │   ├── fft/
│   │   ├── partitioning/        # Partition strategies
│   │   ├── deconvolution/       # Deconvolution engine
│   │   ├── kernel/              # Kernel management
│   │   └── buffers/             # Buffer management
│   └── src/
│       └── (implementations)
│
├── externals/                   # Host integration (NEW)
│   ├── puredata/
│   │   ├── gyrus.conv~.cpp      # Pure Data external
│   │   └── gyrus.deconv~.cpp
│   └── plugdata/                # PlugData integration (if needed)
│
├── examples/                    # Usage examples (NEW)
│   ├── puredata/
│   │   └── *.pd                 # Example patches
│   └── audio/
│       └── *.wav                # Test impulse responses
│
└── docs/                        # Documentation (NEW)
    ├── BUILDING.md              # Build instructions
    ├── ALGORITHMS.md            # DSP algorithm explanations
    └── CONTRIBUTING.md          # Contribution guidelines
```

## Documentation Structure

The `docs/` folder contains detailed technical documentation:

```text
docs/
├── algorithms/          # DSP algorithm explanations
│   ├── partitioning_strategies.md
│   ├── convolution_engine.md
│   └── deconvolution.md       # Design notes (not implemented yet)
├── design/              # Design decisions and architecture discussions
│   ├── fixed_vs_live_kernel.md
│   ├── fft_wrapper_design.md
│   └── architecture_decisions.md
└── api/                 # API documentation (future)
```

**Purpose:**
- `algorithms/`: Mathematical and technical explanations of DSP algorithms
- `design/`: Architectural decisions, trade-offs, and future plans
- `api/`: Detailed API documentation (added when the API stabilizes)

These documents are **reference material** and change less frequently than `ROADMAP.md`.

## Design Decisions

### Why separate `core/` from `externals/`?

**Independence:** The DSP engine doesn't know about Pure Data. This means:
- Easy to test without audio hardware
- Can be reused in other projects
- Changes to Pd API don't affect the core

**Testability:** We can verify DSP correctness with unit tests before integrating with Pd.

### Why use abstract interfaces?

**Flexibility:** We can implement different algorithms without changing the API:
- Multiple FFT backends (KissFFT, FFTW, pffft)
- Multiple partitioning strategies (uniform, progressive, adaptive)
- Multiple convolution methods (overlap-add, overlap-save)

### Why FetchContent for dependencies?

**Simplicity:** Users don't need to manually install KissFFT or Catch2. CMake downloads them automatically during configuration.

**Isolation:** Dependencies stay in `build/_deps/` and don't pollute the repository.

The full list of decisions, with their reasons, is in `docs/design/architecture_decisions.md`.

---

*This document will be updated as the architecture evolves.*