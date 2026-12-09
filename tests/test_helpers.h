#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "gyrus/convolution/ConvolutionEngine.h"

// Helpers shared by the convolution tests.
namespace gyrus_test {

/**
 * @brief Small deterministic noise generator (xorshift32).
 *
 * It is used instead of the <random> distributions, whose output differs between standard
 * library implementations, so that every platform tests exactly the same signals.
 */
class TestNoise {
  public:
    /** @brief Start the sequence from a seed (0 is replaced by 1, which xorshift requires). */
    explicit TestNoise(uint32_t seed) : m_state(seed == 0 ? 1u : seed) {}

    /** @brief Next sample, uniformly distributed in [-1, 1). */
    float next() {
        m_state ^= m_state << 13;
        m_state ^= m_state >> 17;
        m_state ^= m_state << 5;
        // Keep the top 24 bits, which a float represents exactly, and map them to [-1, 1).
        return static_cast<float>(m_state >> 8) / 8388608.0f - 1.0f;
    }

  private:
    uint32_t m_state;
};

/** @brief Create `length` samples of deterministic noise in [-1, 1). */
inline std::vector<float> makeNoise(size_t length, uint32_t seed) {
    TestNoise noise(seed);
    std::vector<float> samples(length);
    for (float &sample : samples) {
        sample = noise.next();
    }
    return samples;
}

/**
 * @brief Reference convolution used to check the engine.
 *
 * Computes y[n] = sum over k of kernel[k] * signal[n - k] directly, in double precision. The
 * result has the same length as the signal (the part beyond it is not produced).
 */
inline std::vector<double> directConvolution(const std::vector<float> &signal,
                                             const std::vector<float> &kernel) {
    std::vector<double> result(signal.size(), 0.0);
    for (size_t n = 0; n < signal.size(); ++n) {
        const size_t taps = std::min(kernel.size(), n + 1);
        double sum = 0.0;
        for (size_t k = 0; k < taps; ++k) {
            sum += static_cast<double>(kernel[k]) * static_cast<double>(signal[n - k]);
        }
        result[n] = sum;
    }
    return result;
}

/**
 * @brief Feed a signal through an initialized engine, one block at a time.
 * @param engine An engine that was initialized with this block size.
 * @param signal Input signal; its length must be a multiple of blockSize.
 * @param blockSize Samples per process() call.
 * @return The concatenated output blocks (same length as the signal).
 */
inline std::vector<float> streamThrough(gyrus::ConvolutionEngine &engine,
                                        const std::vector<float> &signal, size_t blockSize) {
    std::vector<float> output(signal.size(), 0.0f);
    for (size_t start = 0; start + blockSize <= signal.size(); start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }
    return output;
}

/**
 * @brief Largest difference between a signal and its reference, relative to the larger of 1
 *        and the peak of the reference.
 *
 * A relative measure lets one tolerance serve both short and long kernels, whose outputs have
 * very different magnitudes. Returns infinity if the lengths differ.
 */
inline double relativeError(const std::vector<float> &actual, const std::vector<double> &expected) {
    if (actual.size() != expected.size()) {
        return std::numeric_limits<double>::infinity();
    }

    double peak = 1.0;
    double maxDifference = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        peak = std::max(peak, std::fabs(expected[i]));
        maxDifference =
            std::max(maxDifference, std::fabs(static_cast<double>(actual[i]) - expected[i]));
    }
    return maxDifference / peak;
}

} // namespace gyrus_test
