#include "gyrus/kernel/KernelUtils.h"

#include <cmath>
#include <stdexcept>

namespace gyrus {

namespace {

// Natural logarithm of 1000: an amplitude drop of 60 dB is a factor of 1000.
constexpr double kLn1000 = 6.907755278982137;

/**
 * @brief Small deterministic noise generator (xorshift32).
 *
 * It is used instead of the <random> distributions, whose output differs between standard
 * library implementations, so that a given seed produces the same kernel on every platform.
 */
class NoiseGenerator {
  public:
    /** @brief Start the sequence from a seed (0 is replaced by 1, which xorshift requires). */
    explicit NoiseGenerator(std::uint32_t seed) : m_state(seed == 0 ? 1u : seed) {}

    /** @brief Next sample, uniformly distributed in [-1, 1). */
    double next() {
        m_state ^= m_state << 13;
        m_state ^= m_state >> 17;
        m_state ^= m_state << 5;
        return static_cast<double>(m_state) / 2147483648.0 - 1.0;
    }

  private:
    std::uint32_t m_state;
};

} // namespace

std::vector<float> makeExponentialDecayKernel(size_t length, float decayPerSample) {
    if (length == 0) {
        throw std::invalid_argument("Kernel length must be > 0");
    }
    // Written as a negated test so that NaN is rejected as well.
    if (!(decayPerSample > 0.0f && decayPerSample <= 1.0f)) {
        throw std::invalid_argument("Decay per sample must be in the range (0, 1]");
    }

    std::vector<float> kernel(length);

    // Accumulate in double so that long decays do not drift because of float rounding.
    double amplitude = 1.0;
    for (size_t i = 0; i < length; ++i) {
        kernel[i] = static_cast<float>(amplitude);
        amplitude *= decayPerSample;
    }

    return kernel;
}

double decayEnvelope(size_t sampleIndex, double sampleRate, double t60Seconds) {
    return std::exp(-kLn1000 * static_cast<double>(sampleIndex) / (t60Seconds * sampleRate));
}

std::vector<float> makeDecayingNoiseKernel(double sampleRate, double seconds, double t60Seconds,
                                           std::uint32_t seed) {
    // Written as negated tests so that NaN is rejected as well.
    if (!(std::isfinite(sampleRate) && sampleRate > 0.0)) {
        throw std::invalid_argument("Sample rate must be finite and > 0");
    }
    if (!(std::isfinite(seconds) && seconds > 0.0)) {
        throw std::invalid_argument("Kernel duration must be finite and > 0");
    }
    if (!(std::isfinite(t60Seconds) && t60Seconds > 0.0)) {
        throw std::invalid_argument("Reverberation time must be finite and > 0");
    }

    // Round up, so that the kernel is never shorter than the requested duration.
    const double exactLength = std::ceil(seconds * sampleRate);
    if (!(exactLength >= 1.0 && exactLength <= static_cast<double>(kMaxGeneratedKernelLength))) {
        throw std::invalid_argument("Kernel length must be between 1 and 2^26 samples");
    }
    const size_t length = static_cast<size_t>(exactLength);

    std::vector<float> kernel(length);
    NoiseGenerator noise(seed);
    for (size_t i = 0; i < length; ++i) {
        kernel[i] = static_cast<float>(noise.next() * decayEnvelope(i, sampleRate, t60Seconds));
    }

    return kernel;
}

double kernelL1Norm(const float *kernel, size_t size) {
    if (kernel == nullptr) {
        return 0.0;
    }

    double sum = 0.0;
    for (size_t i = 0; i < size; ++i) {
        sum += std::fabs(static_cast<double>(kernel[i]));
    }
    return sum;
}

bool normalizeKernelL1(float *kernel, size_t size) {
    const double norm = kernelL1Norm(kernel, size);

    // Refuse to scale a silent kernel (division by zero) or one containing NaN/infinity.
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return false;
    }

    const double scale = 1.0 / norm;
    for (size_t i = 0; i < size; ++i) {
        kernel[i] = static_cast<float>(kernel[i] * scale);
    }
    return true;
}

double kernelL2Norm(const float *kernel, size_t size) {
    if (kernel == nullptr) {
        return 0.0;
    }

    double sumOfSquares = 0.0;
    for (size_t i = 0; i < size; ++i) {
        const double sample = static_cast<double>(kernel[i]);
        sumOfSquares += sample * sample;
    }
    return std::sqrt(sumOfSquares);
}

bool normalizeKernelL2(float *kernel, size_t size) {
    const double norm = kernelL2Norm(kernel, size);

    // Refuse to scale a silent kernel (division by zero) or one containing NaN/infinity.
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        return false;
    }

    const double scale = 1.0 / norm;
    for (size_t i = 0; i < size; ++i) {
        kernel[i] = static_cast<float>(kernel[i] * scale);
    }
    return true;
}

std::vector<float> makeDefaultKernel(double sampleRate) {
    std::vector<float> kernel = makeDecayingNoiseKernel(
        sampleRate, kDefaultKernelSeconds, kDefaultKernelT60Seconds, kDefaultKernelSeed);

    // The noise is never silent, so this cannot fail; the check keeps a bug from going unseen.
    if (!normalizeKernelL2(kernel.data(), kernel.size())) {
        throw std::logic_error("The default kernel could not be normalized");
    }
    return kernel;
}

} // namespace gyrus
