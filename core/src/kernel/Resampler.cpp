#include "gyrus/kernel/Resampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gyrus/kernel/KernelUtils.h"

namespace gyrus {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Taps on each side of the interpolation point when the cutoff is the Nyquist frequency of the
// result, and the shape of the Kaiser window (beta = 9.6 gives a stop-band of about -95 dB).
constexpr int kHalfLength = 48;
constexpr double kKaiserBeta = 9.6;

// The windowed sinc is tabulated with this many entries per unit of its argument and linearly
// interpolated between them (the error of that is below 1e-7 of the peak).
constexpr int kTableResolution = 2048;

/** @brief Modified Bessel function of the first kind and order 0, from its power series. */
double besselI0(double x) {
    const double quarterSquare = x * x / 4.0;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 200; ++k) {
        term *= quarterSquare / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
        if (term < sum * 1e-17)
            break;
    }
    return sum;
}

/** @brief sin(pi u) / (pi u) times the Kaiser window that is 0 beyond |u| = kHalfLength. */
double windowedSinc(double u) {
    const double sinc = std::fabs(u) < 1e-12 ? 1.0 : std::sin(kPi * u) / (kPi * u);
    const double r = u / static_cast<double>(kHalfLength);
    const double inside = 1.0 - r * r;
    if (inside <= 0.0)
        return 0.0;
    return sinc * besselI0(kKaiserBeta * std::sqrt(inside)) / besselI0(kKaiserBeta);
}

// Entries of the table before and after the range [-kHalfLength, kHalfLength] (zeros), so that
// the interpolation can read around the ends without checking the index.
constexpr size_t kTableGuardBefore = 1;
constexpr size_t kTableGuardAfter = 2;
constexpr size_t kTableCore = static_cast<size_t>(2 * kHalfLength) * kTableResolution + 1;

/**
 * @brief The windowed sinc for u from -kHalfLength to kHalfLength, kTableResolution entries per
 *        unit, preceded and followed by zeros. Built once and shared.
 */
const std::vector<double> &windowTable() {
    static const std::vector<double> table = [] {
        std::vector<double> values(kTableGuardBefore + kTableCore + kTableGuardAfter, 0.0);
        for (size_t j = 0; j < kTableCore; ++j) {
            const double u = -static_cast<double>(kHalfLength) +
                             static_cast<double>(j) / static_cast<double>(kTableResolution);
            values[kTableGuardBefore + j] = windowedSinc(u);
        }
        return values;
    }();
    return table;
}

} // namespace

std::vector<float> resampleKernel(const float *kernel, size_t size, double sourceRate,
                                  double targetRate) {
    if (!std::isfinite(sourceRate) || sourceRate <= 0.0 || !std::isfinite(targetRate) ||
        targetRate <= 0.0)
        throw std::invalid_argument("Sample rates must be finite and > 0");
    const double rateRatio = targetRate / sourceRate;
    if (rateRatio > kMaxResampleRatio || rateRatio < 1.0 / kMaxResampleRatio)
        throw std::invalid_argument("The ratio of the sample rates is too large");
    if (size == 0)
        return {};
    if (kernel == nullptr)
        throw std::invalid_argument("Kernel pointer is null");

    // Nothing to do if the rates are the same.
    if (std::fabs(rateRatio - 1.0) < 1e-12)
        return std::vector<float>(kernel, kernel + size);

    // The result is ceil(size * rateRatio) samples long; the factor keeps rounding errors of the
    // product from adding a sample.
    const double exactSize = static_cast<double>(size) * rateRatio;
    if (exactSize > static_cast<double>(kMaxGeneratedKernelLength))
        throw std::invalid_argument("The resampled kernel would be too long");
    const size_t outSize =
        std::max<size_t>(1, static_cast<size_t>(std::ceil(exactSize * (1.0 - 1e-12))));

    // Lowpass the signal at the Nyquist frequency of the lower rate: the window is stretched by
    // 1 / cutoff input samples when the rate goes down.
    const double cutoff = std::min(1.0, rateRatio);
    const double halfSpan = static_cast<double>(kHalfLength) / cutoff;
    const double step = 1.0 / rateRatio; // Input samples per output sample.
    const double gain = sourceRate / targetRate;

    const std::vector<double> &table = windowTable();

    std::vector<float> result(outSize);
    const long long inSize = static_cast<long long>(size);
    for (size_t m = 0; m < outSize; ++m) {
        const double position = static_cast<double>(m) * step; // In input samples.
        const long long first = static_cast<long long>(std::ceil(position - halfSpan));
        const long long last = static_cast<long long>(std::floor(position + halfSpan));

        // Position in the table of the first tap, and how far it moves from tap to tap. The
        // arguments stay within [-kHalfLength, kHalfLength] up to rounding errors, which the
        // zeros at the ends of the table absorb.
        double index =
            (cutoff * (static_cast<double>(first) - position) + static_cast<double>(kHalfLength)) *
                kTableResolution +
            static_cast<double>(kTableGuardBefore);
        const double indexStep = cutoff * kTableResolution;

        double weightSum = 0.0;
        double signalSum = 0.0;
        for (long long n = first; n <= last; ++n, index += indexStep) {
            const size_t i = static_cast<size_t>(index);
            const double fraction = index - static_cast<double>(i);
            const double weight = table[i] + fraction * (table[i + 1] - table[i]);
            weightSum += weight;
            if (n >= 0 && n < inSize)
                signalSum += weight * static_cast<double>(kernel[n]);
        }

        // Dividing by the sum of the weights makes a constant signal exact whatever the position
        // of the point; taps outside the kernel count as zero samples.
        result[m] = static_cast<float>(gain * signalSum / weightSum);
    }
    return result;
}

} // namespace gyrus
