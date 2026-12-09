#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gyrus {

/**
 * @brief Duration of the default kernel, in seconds.
 *
 * The project requires kernels of at least half a second, so the default kernel lasts twice that.
 */
constexpr double kDefaultKernelSeconds = 1.0;

/** @brief Reverberation time of the default kernel: how long its envelope takes to fall by 60 dB.
 */
constexpr double kDefaultKernelT60Seconds = 0.8;

/**
 * @brief Seed of the noise in the default kernel ("KERN" in ASCII).
 *
 * A fixed seed makes the default kernel identical on every run and on every platform.
 */
constexpr std::uint32_t kDefaultKernelSeed = 0x4B45524Eu;

/** @brief Longest kernel, in samples, that the generators accept (a guard against absurd sizes). */
constexpr size_t kMaxGeneratedKernelLength = size_t{1} << 26;

/**
 * @brief Build a kernel whose samples decay exponentially: kernel[i] = decayPerSample^i.
 *
 * Useful as a simple, predictable test kernel (it behaves like a long low-pass filter).
 * @param length Number of samples (must be > 0).
 * @param decayPerSample Multiplier applied from one sample to the next, in the range (0, 1].
 * @throws std::invalid_argument if length is 0 or decayPerSample is outside (0, 1].
 */
std::vector<float> makeExponentialDecayKernel(size_t length, float decayPerSample);

/**
 * @brief Amplitude envelope of a kernel that falls by 60 dB in `t60Seconds`.
 *
 * It is 1 at sample 0 and 0.001 (-60 dB) at sample t60Seconds * sampleRate, and keeps decaying
 * exponentially in between and beyond.
 * @param sampleIndex Position in the kernel, in samples.
 * @param sampleRate Sample rate in Hz (must be > 0).
 * @param t60Seconds Time to fall by 60 dB, in seconds (must be > 0).
 * @return The envelope value at that sample.
 */
double decayEnvelope(size_t sampleIndex, double sampleRate, double t60Seconds);

/**
 * @brief Build a synthetic reverb tail: white noise under an exponentially decaying envelope.
 *
 * Convolving a signal with such a kernel adds a dense reverberation, which makes it the classic
 * test impulse response. The kernel is not normalized: sample i is a noise value in [-1, 1)
 * times decayEnvelope(i). Use normalizeKernelL2() to set its level.
 * @param sampleRate Sample rate in Hz (finite, > 0).
 * @param seconds Duration of the kernel in seconds (finite, > 0). The kernel has
 *        ceil(seconds * sampleRate) samples, so it is never shorter than requested.
 * @param t60Seconds Time the envelope takes to fall by 60 dB, in seconds (finite, > 0).
 * @param seed Seed of the noise generator; the same seed always gives the same kernel.
 * @throws std::invalid_argument if a parameter is not finite and > 0, or if the kernel would be
 *         longer than kMaxGeneratedKernelLength samples.
 */
std::vector<float> makeDecayingNoiseKernel(double sampleRate, double seconds, double t60Seconds,
                                           std::uint32_t seed);

/**
 * @brief Compute the L1 norm of a kernel, i.e. the sum of its absolute sample values.
 *
 * The L1 norm is the worst-case gain of a kernel: convolving a signal with it can never produce
 * a sample larger than (largest input magnitude) * (L1 norm).
 * @param kernel Pointer to the kernel samples.
 * @param size Number of samples.
 * @return The L1 norm, or 0 if kernel is null or size is 0.
 */
double kernelL1Norm(const float *kernel, size_t size);

/**
 * @brief Scale a kernel in place so that its L1 norm is exactly 1.
 *
 * After this call, convolving with the kernel can never make a signal louder than its peak, so a
 * full-scale input cannot clip. The shape of the kernel is not changed. For a long kernel made
 * of noise this is a very strong attenuation; see normalizeKernelL2() for a level that matches
 * the loudness of the input instead.
 * @param kernel Pointer to the kernel samples (modified in place).
 * @param size Number of samples.
 * @return true if the kernel was scaled; false, leaving it untouched, if the kernel is null,
 *         empty, silent or contains non-finite values.
 */
bool normalizeKernelL1(float *kernel, size_t size);

/**
 * @brief Compute the L2 norm of a kernel, i.e. the square root of the sum of its squared samples.
 * @param kernel Pointer to the kernel samples.
 * @param size Number of samples.
 * @return The L2 norm, or 0 if kernel is null or size is 0.
 */
double kernelL2Norm(const float *kernel, size_t size);

/**
 * @brief Scale a kernel in place so that its energy (sum of squared samples) is exactly 1.
 *
 * With unit energy, white noise keeps its level when it is convolved with the kernel, and other
 * broadband signals keep about their loudness. This is the usual convention for reverb kernels.
 * It does not guarantee the absence of clipping: at some frequencies the kernel amplifies.
 * @param kernel Pointer to the kernel samples (modified in place).
 * @param size Number of samples.
 * @return true if the kernel was scaled; false, leaving it untouched, if the kernel is null,
 *         empty, silent or contains non-finite values.
 */
bool normalizeKernelL2(float *kernel, size_t size);

/**
 * @brief Build the kernel that gyrus.conv~ uses when it is not given another one.
 *
 * It is a synthetic reverb tail (makeDecayingNoiseKernel() with kDefaultKernelSeconds,
 * kDefaultKernelT60Seconds and kDefaultKernelSeed) scaled to unit energy. It is built for the
 * given sample rate, so its duration in seconds is the same at every rate and never below 0.5 s.
 * @param sampleRate Sample rate in Hz (finite, > 0).
 * @return The kernel, ceil(kDefaultKernelSeconds * sampleRate) samples long.
 * @throws std::invalid_argument if sampleRate is not finite and > 0, or is so high that the kernel
 *         would be longer than kMaxGeneratedKernelLength samples.
 */
std::vector<float> makeDefaultKernel(double sampleRate);

} // namespace gyrus
