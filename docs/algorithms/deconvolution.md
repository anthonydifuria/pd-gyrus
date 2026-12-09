# Deconvolution

> **Status: design notes, not implemented yet.** `gyrus.deconv~` and a `DeconvolutionEngine` are planned for v0.3.0 (see `ROADMAP.md`). This document records the intended approach so the implementation can follow it.

## The problem

Suppose a system with an unknown impulse response `h` is excited with a known signal `x` (the *reference*) and its output `y` (the *response*) is recorded. Then `y = x * h`, where `*` is convolution. Deconvolution estimates `h` from `x` and `y`. The same machinery also builds an inverse filter that undoes the effect of a known `h`.

## Spectral division

In the frequency domain convolution becomes multiplication, `Y(f) = X(f) * H(f)`, so in principle `H(f) = Y(f) / X(f)`. This is unstable wherever `|X(f)|` is close to zero (empty frequency bands, noise): the division amplifies the noise without limit.

## Regularized inverse

The planned engine uses Tikhonov regularization:

    H(f) = conj(X(f)) * Y(f) / ( |X(f)|^2 + lambda )

- Where `|X(f)|^2` is much larger than `lambda`, the result is the exact division `Y / X`.
- Where `|X(f)|^2` is much smaller than `lambda`, the result fades smoothly to zero instead of exploding.
- `lambda`, the regularization parameter (a `lambda` message in the Pure Data external), trades precision for stability: larger values give smoother estimates that tolerate more noise.

`lambda` can be a constant or depend on frequency, for example a small fraction of the average power of `X`.

## Planned operating modes

| Mode | Description |
|---|---|
| Offline | `x` and `y` are complete (arrays or files): transform both, apply the formula, transform back. |
| Capture and solve | Record `x` and `y` into buffers on request, then solve once (`solve` message); `clear` starts over. |
| Real-time estimation | Keep updating the estimate block by block while audio streams in, using partitions as the convolution engine does. |

## Planned Pure Data interface

`gyrus.deconv~` with two signal inlets (reference and response) and the messages `solve`, `clear` and `lambda <float>`, as listed in the roadmap.

## Open questions

- Which default `lambda` to use, and whether to derive it from the measured noise floor.
- How to window captured data so that circular-convolution artifacts do not leak into the estimate in offline mode.
- How an estimated kernel is handed over to `gyrus.conv~` (a shared array or a message).
