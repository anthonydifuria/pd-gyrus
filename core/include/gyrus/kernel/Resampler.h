#pragma once

#include <cstddef>
#include <vector>

namespace gyrus {

/** @brief Largest ratio between two sample rates that resampleKernel() accepts (either way). */
constexpr double kMaxResampleRatio = 128.0;

/**
 * @brief Convert an impulse response from one sample rate to another.
 *
 * The result is the same system seen at the new sample rate: its frequency response is the one
 * of the original, so the gain does not change (for example the sum of the samples, the gain at
 * 0 Hz, stays the same). It is not a plain resampling of the sample values, which would make the
 * kernel louder or quieter when the rate changes: the sample values are scaled by
 * sourceRate / targetRate. A band-limited signal that starts with a jump rings before it; there
 * is no time before the start of a kernel, so that ringing is cut, and the sum of a kernel that
 * starts abruptly (an impulse at sample 0, say) changes by about as much as its first sample.
 *
 * Method: band-limited interpolation with a Kaiser-windowed sinc (96 taps), with its cutoff
 * moved down to the new Nyquist frequency when the rate goes down, so that nothing aliases. The
 * kernel is taken to be zero outside its samples. Measured with sine waves: the error is below
 * -95 dB up to 0.45 times the lower of the two sample rates, and a sine above 0.6 times the new
 * sample rate is removed by more than 100 dB when the rate goes down (the transition band lies in
 * between). Sample i of the result is the kernel at time i / targetRate, so the start of the
 * kernel stays at 0 and the kernel keeps its length in seconds.
 *
 * It is not real-time safe: it allocates and takes time proportional to the length of the result
 * (about 0.1 s for 2 s of audio).
 * @param kernel Pointer to the kernel samples.
 * @param size Number of samples. 0 gives an empty result.
 * @param sourceRate Sample rate of the kernel in Hz (finite, > 0).
 * @param targetRate Sample rate wanted in Hz (finite, > 0).
 * @return The kernel at the new rate, ceil(size * targetRate / sourceRate) samples long (a copy
 *         of the input if the two rates are the same).
 * @throws std::invalid_argument if kernel is null and size > 0, if a rate is not finite and > 0,
 *         if the ratio of the rates is above kMaxResampleRatio (or below its inverse), or if the
 *         result would be longer than kMaxGeneratedKernelLength samples.
 */
std::vector<float> resampleKernel(const float *kernel, size_t size, double sourceRate,
                                  double targetRate);

} // namespace gyrus
