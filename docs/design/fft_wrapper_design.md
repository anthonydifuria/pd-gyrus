# FFT Wrapper Design

## Goal

The DSP core must not depend on one particular FFT library. `FFTWrapper` is a small abstract interface, and `KissFFTWrapper` is the only implementation today.

## Interface contract

- **Real input only.** `forward()` takes `N` real samples and produces the `N/2 + 1` distinct bins of the spectrum; the remaining bins are the complex-conjugate mirror and are not stored.
- **`inverse()` is normalized.** It divides by `N`, so `inverse(forward(x))` reproduces `x` up to rounding. Callers never rescale.
- **Buffers are `std::vector`s sized by the caller.** The wrapper checks the sizes and throws `std::invalid_argument` instead of reading or writing out of bounds. A transform itself performs no allocation, so it can run on an audio thread.
- **Size rules.** `N` must be even and at least 2; `KissFFTWrapper` rejects anything else in its constructor. The convolution engine always uses powers of two.
- **Not thread-safe and not copyable.** An instance owns KissFFT plans, which contain scratch memory. Use one instance per thread.

## Why KissFFT

- BSD licensed and tiny: a single C library with no build dependencies. CMake downloads it with `FetchContent` and it is linked statically, so the Pure Data external is one self-contained file.
- Fast enough for the block sizes used here.

Powers of two are recommended for `N`: KissFFT then uses its radix-2/4 butterflies, which never allocate while transforming. Other even sizes work, but sizes with large prime factors take a slow generic path that may allocate scratch memory.

## Alternatives considered

| Library | Notes |
|---|---|
| FFTW | Very fast on many CPUs, but GPL licensed: it would constrain the licence of Gyrus and of every external built from it. |
| pffft | Permissive licence and SIMD optimized: a good candidate if the FFT becomes the bottleneck. |

Switching backend means writing a new `FFTWrapper` implementation; nothing else has to change.

## Possible improvements

- A pointer-based overload (`const float *` and `std::complex<float> *`) would let the convolution engine transform directly into slices of one large buffer instead of separate vectors.
