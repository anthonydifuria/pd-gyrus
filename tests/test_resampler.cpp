#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "gyrus/kernel/KernelUtils.h"
#include "gyrus/kernel/Resampler.h"
#include "test_helpers.h"

namespace {

constexpr double kPi = 3.14159265358979323846;

/** @brief A sine wave of the given frequency and phase at a sample rate. */
std::vector<float> makeSine(size_t length, double frequency, double sampleRate, double phase) {
    std::vector<float> signal(length);
    for (size_t i = 0; i < length; ++i)
        signal[i] = static_cast<float>(
            std::sin(2.0 * kPi * frequency * static_cast<double>(i) / sampleRate + phase));
    return signal;
}

/**
 * @brief Largest difference between the middle of a resampled sine wave and the exact sine wave
 *        at the new rate, relative to the amplitude it should have.
 *
 * The amplitude of the result is sourceRate / targetRate (the gain is kept, see
 * resampleKernel()). The ends are left out because the kernel is cut there.
 */
double sineError(double frequency, double sourceRate, double targetRate) {
    const double phase = 0.3;
    const std::vector<float> input = makeSine(20000, frequency, sourceRate, phase);
    const std::vector<float> output =
        gyrus::resampleKernel(input.data(), input.size(), sourceRate, targetRate);

    const double amplitude = sourceRate / targetRate;
    const size_t margin = 200 + static_cast<size_t>(200.0 * std::max(sourceRate / targetRate,
                                                                     targetRate / sourceRate));
    REQUIRE(output.size() > 2 * margin);
    double worst = 0.0;
    for (size_t m = margin; m < output.size() - margin; ++m) {
        const double expected =
            amplitude *
            std::sin(2.0 * kPi * frequency * static_cast<double>(m) / targetRate + phase);
        worst = std::max(worst, std::fabs(static_cast<double>(output[m]) - expected));
    }
    return worst / amplitude;
}

/** @brief Largest absolute value in the middle of a signal. */
double middlePeak(const std::vector<float> &signal, size_t margin) {
    double peak = 0.0;
    for (size_t i = margin; i + margin < signal.size(); ++i)
        peak = std::max(peak, static_cast<double>(std::fabs(signal[i])));
    return peak;
}

} // namespace

TEST_CASE("The same rate gives the same kernel", "[resampler]") {
    const std::vector<float> kernel = gyrus_test::makeNoise(300, 5);
    CHECK(gyrus::resampleKernel(kernel.data(), kernel.size(), 48000.0, 48000.0) == kernel);
}

TEST_CASE("The result has ceil(size * targetRate / sourceRate) samples", "[resampler]") {
    struct Case {
        size_t size;
        double source;
        double target;
        size_t expected;
    };
    const Case cases[] = {{44100, 44100.0, 48000.0, 48000}, {48000, 48000.0, 44100.0, 44100},
                          {1000, 22050.0, 44100.0, 2000},   {1001, 44100.0, 22050.0, 501},
                          {1000, 44100.0, 22050.0, 500},    {1, 44100.0, 22050.0, 1},
                          {1, 22050.0, 44100.0, 2},         {96000, 96000.0, 44100.0, 44100},
                          {10, 8000.0, 48000.0, 60},        {441000, 44100.0, 192000.0, 1920000}};
    for (const Case &c : cases) {
        CAPTURE(c.size, c.source, c.target);
        const std::vector<float> kernel(c.size, 0.25f);
        CHECK(gyrus::resampleKernel(kernel.data(), kernel.size(), c.source, c.target).size() ==
              c.expected);
    }
}

TEST_CASE("Invalid arguments are refused", "[resampler]") {
    const std::vector<float> kernel(100, 1.0f);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), 0.0, 48000.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), 48000.0, 0.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), -44100.0, 48000.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), 44100.0, nan),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), inf, 44100.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(nullptr, 10, 44100.0, 48000.0), std::invalid_argument);

    // A ratio of the rates beyond kMaxResampleRatio, in both directions.
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), 1000.0, 1000.0 * 129.0),
                    std::invalid_argument);
    CHECK_THROWS_AS(gyrus::resampleKernel(kernel.data(), kernel.size(), 129000.0, 1000.0),
                    std::invalid_argument);
    CHECK_NOTHROW(gyrus::resampleKernel(kernel.data(), kernel.size(), 1000.0, 128000.0));
    CHECK_NOTHROW(gyrus::resampleKernel(kernel.data(), kernel.size(), 128000.0, 1000.0));

    // A result that would be too long is refused before anything is allocated.
    const std::vector<float> big(size_t{1} << 20, 0.0f);
    CHECK_THROWS_AS(gyrus::resampleKernel(big.data(), big.size(), 1000.0, 128000.0),
                    std::invalid_argument);

    // An empty kernel gives an empty result, whatever the pointer.
    CHECK(gyrus::resampleKernel(nullptr, 0, 44100.0, 48000.0).empty());
    CHECK(gyrus::resampleKernel(kernel.data(), 0, 44100.0, 48000.0).empty());
}

TEST_CASE("An impulse stays an impulse of the same area", "[resampler]") {
    SECTION("rate doubled: the impulse becomes a sinc of half the height") {
        std::vector<float> kernel(100, 0.0f);
        kernel[20] = 1.0f;
        const std::vector<float> out =
            gyrus::resampleKernel(kernel.data(), kernel.size(), 24000.0, 48000.0);
        REQUIRE(out.size() == 200);
        CHECK(std::fabs(out[40] - 0.5f) < 1e-5f);
        // The kernel is a sinc: 0 at whole numbers of samples, 2/pi at half a sample, and so on.
        // The window that cuts it to 96 taps changes the values near the centre by up to 5e-4 of
        // the peak (the response falls off between 0.47 and 0.53 times the sample rate).
        const float half = 0.5f * 2.0f / static_cast<float>(kPi);
        CHECK(std::fabs(out[38]) < 1e-5f);
        CHECK(std::fabs(out[42]) < 1e-5f);
        CHECK(std::fabs(out[41] - half) < 1e-3f);
        CHECK(std::fabs(out[39] - half) < 1e-3f);
        CHECK(std::fabs(out[43] + half / 3.0f) < 1e-3f);
        CHECK(std::fabs(out[37] + half / 3.0f) < 1e-3f);
        const double area = std::accumulate(out.begin(), out.end(), 0.0);
        CHECK(std::fabs(area - 1.0) < 5e-3);
    }
    SECTION("rate halved: the impulse stays one sample high") {
        std::vector<float> kernel(200, 0.0f);
        kernel[40] = 1.0f;
        const std::vector<float> out =
            gyrus::resampleKernel(kernel.data(), kernel.size(), 48000.0, 24000.0);
        REQUIRE(out.size() == 100);
        CHECK(std::fabs(out[20] - 1.0f) < 1e-5f);
        for (size_t m = 0; m < out.size(); ++m) {
            if (m != 20) {
                CAPTURE(m);
                CHECK(std::fabs(out[m]) < 1e-5f);
            }
        }
    }
    SECTION("a unit impulse at the very start does not lose its height at the edge") {
        std::vector<float> kernel(500, 0.0f);
        kernel[0] = 1.0f;
        const std::vector<float> out =
            gyrus::resampleKernel(kernel.data(), kernel.size(), 44100.0, 48000.0);
        // sourceRate / targetRate times the sinc, which is 1 at its centre.
        CHECK(std::fabs(out[0] - 44100.0f / 48000.0f) < 1e-4f);
    }
}

TEST_CASE("The sum of the samples (the gain at 0 Hz) is kept", "[resampler]") {
    const double rates[][2] = {{44100.0, 48000.0}, {48000.0, 44100.0}, {44100.0, 96000.0},
                               {96000.0, 44100.0}, {48000.0, 8000.0},  {8000.0, 48000.0}};

    SECTION("a smooth kernel: only the rounding of the interpolation is left") {
        std::vector<float> kernel(2000);
        for (size_t n = 0; n < kernel.size(); ++n) {
            const double x = (static_cast<double>(n) - 1000.0) / 150.0;
            kernel[n] = static_cast<float>(std::exp(-x * x));
        }
        const double sum = std::accumulate(kernel.begin(), kernel.end(), 0.0);
        for (const auto &r : rates) {
            CAPTURE(r[0], r[1]);
            const std::vector<float> out =
                gyrus::resampleKernel(kernel.data(), kernel.size(), r[0], r[1]);
            const double outSum = std::accumulate(out.begin(), out.end(), 0.0);
            CHECK(std::fabs(outSum - sum) < 1e-4 * sum);
        }
    }
    SECTION("a kernel that starts with a jump loses part of the ringing before its start") {
        // Band-limited interpolation puts ringing before an edge; there is no time before the
        // start of a kernel, so that part is cut. For a jump of 1 the sum changes by less than 1.
        const std::vector<float> kernel = gyrus::makeExponentialDecayKernel(2000, 0.995f);
        const double sum = std::accumulate(kernel.begin(), kernel.end(), 0.0);
        for (const auto &r : rates) {
            CAPTURE(r[0], r[1]);
            const std::vector<float> out =
                gyrus::resampleKernel(kernel.data(), kernel.size(), r[0], r[1]);
            const double outSum = std::accumulate(out.begin(), out.end(), 0.0);
            CHECK(std::fabs(outSum - sum) < 0.5);
        }
    }
}

TEST_CASE("A constant signal is scaled exactly by sourceRate / targetRate", "[resampler]") {
    const double rates[][2] = {{44100.0, 48000.0},
                               {48000.0, 44100.0},
                               {22050.0, 96000.0},
                               {96000.0, 22050.0},
                               {48000.0, 47999.0}};
    for (const auto &r : rates) {
        CAPTURE(r[0], r[1]);
        const std::vector<float> kernel(6000, 1.0f);
        const std::vector<float> out =
            gyrus::resampleKernel(kernel.data(), kernel.size(), r[0], r[1]);
        const double expected = r[0] / r[1];
        for (size_t m = 500; m + 500 < out.size(); ++m)
            REQUIRE(std::fabs(static_cast<double>(out[m]) - expected) < 1e-6 * expected);
    }
}

TEST_CASE("A sine wave comes out as the same sine wave at the new rate", "[resampler]") {
    // Frequencies as fractions of the lower of the two rates; the error is below -97 dB (1.4e-5)
    // up to 0.4 and a phase or timing error would be far larger.
    const double rates[][2] = {{44100.0, 48000.0},  {48000.0, 44100.0}, {96000.0, 48000.0},
                               {48000.0, 96000.0},  {22050.0, 44100.0}, {44100.0, 22050.0},
                               {192000.0, 44100.0}, {48000.0, 8000.0},  {44100.0, 44101.0}};
    for (const auto &r : rates) {
        const double lower = std::min(r[0], r[1]);
        for (double fraction : {0.01, 0.1, 0.25, 0.4}) {
            CAPTURE(r[0], r[1], fraction);
            CHECK(sineError(fraction * lower, r[0], r[1]) < 3e-5);
        }
    }
}

TEST_CASE("Frequencies above the new Nyquist frequency are removed, not folded back",
          "[resampler]") {
    const double rates[][2] = {
        {48000.0, 24000.0}, {96000.0, 44100.0}, {48000.0, 44100.0}, {44100.0, 22050.0}};
    for (const auto &r : rates) {
        const double newNyquist = r[1] / 2.0;
        for (double multiple : {1.2, 1.5, 1.9}) {
            const double frequency = multiple * newNyquist;
            if (frequency >= r[0] / 2.0)
                continue;
            CAPTURE(r[0], r[1], frequency);
            const std::vector<float> input = makeSine(20000, frequency, r[0], 0.7);
            const std::vector<float> out =
                gyrus::resampleKernel(input.data(), input.size(), r[0], r[1]);
            // Compared with the amplitude the wave would have if it was kept.
            CHECK(middlePeak(out, 500) / (r[0] / r[1]) < 2e-5);
        }
    }
}

TEST_CASE("Rounding of the interpolation table is not audible", "[resampler]") {
    // A rate ratio that is far from a simple fraction makes every output sample fall at a
    // different place between two input samples, so every phase of the table is used.
    const double source = 44100.0;
    const double target = 48000.0 * (1.0 + 1.0 / 3.0) * 0.7123;
    CHECK(sineError(2000.0, source, target) < 3e-5);
    CHECK(sineError(7000.0, target, source) < 3e-5);
}

TEST_CASE("A long kernel is resampled in reasonable time and keeps its energy", "[resampler]") {
    const std::vector<float> kernel = gyrus::makeDecayingNoiseKernel(48000.0, 4.0, 1.5, 1234);
    const std::vector<float> out =
        gyrus::resampleKernel(kernel.data(), kernel.size(), 48000.0, 44100.0);
    CHECK(out.size() == 176400);

    // Noise below the new Nyquist frequency keeps its level per Hz: the energy scales with
    // sourceRate / targetRate (the samples are larger by that factor and there are fewer of them),
    // and the part above 22 kHz that is removed is small for noise that is white up to 24 kHz.
    const double inEnergy = gyrus::kernelL2Norm(kernel.data(), kernel.size());
    const double outEnergy = gyrus::kernelL2Norm(out.data(), out.size());
    const double expected = inEnergy * std::sqrt(44100.0 / 48000.0);
    CHECK(std::fabs(outEnergy / expected - 1.0) < 0.05);
}
