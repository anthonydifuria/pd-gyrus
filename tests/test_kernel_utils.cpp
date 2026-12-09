#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "gyrus/kernel/KernelUtils.h"
#include "test_helpers.h"

TEST_CASE("makeExponentialDecayKernel produces a geometric sequence", "[kernel]") {
    SECTION("Values and size") {
        const std::vector<float> kernel = gyrus::makeExponentialDecayKernel(5, 0.5f);

        REQUIRE(kernel.size() == 5);
        const float expected[] = {1.0f, 0.5f, 0.25f, 0.125f, 0.0625f};
        for (size_t i = 0; i < kernel.size(); ++i) {
            REQUIRE_THAT(kernel[i], Catch::Matchers::WithinAbs(expected[i], 1e-7f));
        }
    }

    SECTION("A decay of 1 gives a constant kernel") {
        const std::vector<float> kernel = gyrus::makeExponentialDecayKernel(8, 1.0f);
        REQUIRE(std::all_of(kernel.begin(), kernel.end(), [](float v) { return v == 1.0f; }));
    }

    SECTION("Long decays stay accurate") {
        // 0.9995^23999 = exp(23999 * ln(0.9995)), computed independently in double precision.
        const std::vector<float> kernel = gyrus::makeExponentialDecayKernel(24000, 0.9995f);
        const double expectedLast = std::exp(23999.0 * std::log(static_cast<double>(0.9995f)));
        REQUIRE_THAT(static_cast<double>(kernel.back()),
                     Catch::Matchers::WithinRel(expectedLast, 1e-4));
    }

    SECTION("Invalid arguments are rejected") {
        REQUIRE_THROWS_AS(gyrus::makeExponentialDecayKernel(0, 0.5f), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeExponentialDecayKernel(10, 0.0f), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeExponentialDecayKernel(10, -0.5f), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeExponentialDecayKernel(10, 1.5f), std::invalid_argument);
        REQUIRE_THROWS_AS(
            gyrus::makeExponentialDecayKernel(10, std::numeric_limits<float>::quiet_NaN()),
            std::invalid_argument);
    }
}

TEST_CASE("kernelL1Norm sums absolute values", "[kernel]") {
    const std::vector<float> kernel = {1.0f, -2.0f, 3.0f};

    REQUIRE_THAT(gyrus::kernelL1Norm(kernel.data(), kernel.size()),
                 Catch::Matchers::WithinAbs(6.0, 1e-12));
    REQUIRE(gyrus::kernelL1Norm(nullptr, 3) == 0.0);
    REQUIRE(gyrus::kernelL1Norm(kernel.data(), 0) == 0.0);
}

TEST_CASE("normalizeKernelL1 scales a kernel to unit L1 norm", "[kernel]") {
    SECTION("Scales and keeps the shape of the kernel") {
        std::vector<float> kernel = {1.0f, -2.0f, 3.0f, -4.0f};

        REQUIRE(gyrus::normalizeKernelL1(kernel.data(), kernel.size()));

        REQUIRE_THAT(gyrus::kernelL1Norm(kernel.data(), kernel.size()),
                     Catch::Matchers::WithinAbs(1.0, 1e-6));
        // Signs and ratios between samples are untouched: the original norm was 10.
        REQUIRE_THAT(kernel[0], Catch::Matchers::WithinAbs(0.1f, 1e-6f));
        REQUIRE_THAT(kernel[1], Catch::Matchers::WithinAbs(-0.2f, 1e-6f));
        REQUIRE_THAT(kernel[2], Catch::Matchers::WithinAbs(0.3f, 1e-6f));
        REQUIRE_THAT(kernel[3], Catch::Matchers::WithinAbs(-0.4f, 1e-6f));
    }

    SECTION("Refuses kernels it cannot scale and leaves them untouched") {
        std::vector<float> silent(4, 0.0f);
        REQUIRE_FALSE(gyrus::normalizeKernelL1(silent.data(), silent.size()));
        REQUIRE(std::all_of(silent.begin(), silent.end(), [](float v) { return v == 0.0f; }));

        std::vector<float> withNaN = {1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
        REQUIRE_FALSE(gyrus::normalizeKernelL1(withNaN.data(), withNaN.size()));
        REQUIRE(withNaN[0] == 1.0f);

        std::vector<float> withInfinity = {1.0f, std::numeric_limits<float>::infinity()};
        REQUIRE_FALSE(gyrus::normalizeKernelL1(withInfinity.data(), withInfinity.size()));
        REQUIRE(withInfinity[0] == 1.0f);

        REQUIRE_FALSE(gyrus::normalizeKernelL1(nullptr, 4));
        REQUIRE_FALSE(gyrus::normalizeKernelL1(silent.data(), 0));
    }
}

TEST_CASE("A normalized kernel cannot make the output louder than the input",
          "[kernel][convolution]") {
    const size_t blockSize = 128;

    SECTION("Random kernel, full-scale random input") {
        std::vector<float> kernel = gyrus_test::makeNoise(2000, 5);
        REQUIRE(gyrus::normalizeKernelL1(kernel.data(), kernel.size()));

        // A signal that jumps between -1 and +1 is the loudest input a float signal can have.
        std::vector<float> signal = gyrus_test::makeNoise(blockSize * 40, 6);
        for (float &sample : signal) {
            sample = sample < 0.0f ? -1.0f : 1.0f;
        }

        gyrus::OverlapAddConvolutionEngine engine;
        engine.initialize(kernel.data(), kernel.size(), blockSize);
        const std::vector<float> output = gyrus_test::streamThrough(engine, signal, blockSize);

        const float peak =
            std::fabs(*std::max_element(output.begin(), output.end(), [](float a, float b) {
                return std::fabs(a) < std::fabs(b);
            }));
        REQUIRE(peak <= 1.0001f);
    }

    SECTION("An exponential decay normalized to unit L1 norm has unity gain at DC") {
        // A 0.5 s exponential decay at 48 kHz, normalized.
        std::vector<float> kernel = gyrus::makeExponentialDecayKernel(24000, 0.9995f);
        REQUIRE(gyrus::normalizeKernelL1(kernel.data(), kernel.size()));

        // A constant full-scale input settles to the sum of the kernel, which is 1 here, once
        // the whole kernel has been filled (24000 samples = 375 blocks of 64).
        const size_t blockSamples = 64;
        const std::vector<float> signal(blockSamples * 400, 1.0f);

        gyrus::OverlapAddConvolutionEngine engine;
        engine.initialize(kernel.data(), kernel.size(), blockSamples);
        const std::vector<float> output = gyrus_test::streamThrough(engine, signal, blockSamples);

        const float peak = *std::max_element(output.begin(), output.end());
        REQUIRE(peak <= 1.0001f);
        REQUIRE_THAT(output.back(), Catch::Matchers::WithinAbs(1.0f, 1e-4f));
    }
}

namespace {

/** @brief Root-mean-square level of a signal, ignoring its first `skip` samples. */
double rmsLevel(const std::vector<float> &signal, size_t skip) {
    double sumOfSquares = 0.0;
    for (size_t i = skip; i < signal.size(); ++i) {
        sumOfSquares += static_cast<double>(signal[i]) * static_cast<double>(signal[i]);
    }
    return std::sqrt(sumOfSquares / static_cast<double>(signal.size() - skip));
}

} // namespace

TEST_CASE("decayEnvelope falls by 60 dB after the reverberation time", "[kernel]") {
    const double sampleRate = 48000.0;
    const double t60Seconds = 0.8;
    const size_t t60Samples = 38400; // 0.8 s at 48 kHz

    REQUIRE(gyrus::decayEnvelope(0, sampleRate, t60Seconds) == 1.0);
    REQUIRE_THAT(gyrus::decayEnvelope(t60Samples, sampleRate, t60Seconds),
                 Catch::Matchers::WithinRel(0.001, 1e-9));
    // Halfway through, the level is 30 dB down: the square root of 0.001.
    REQUIRE_THAT(gyrus::decayEnvelope(t60Samples / 2, sampleRate, t60Seconds),
                 Catch::Matchers::WithinRel(std::sqrt(0.001), 1e-9));

    bool alwaysFalling = true;
    for (size_t i = 1; i < 2000; ++i) {
        alwaysFalling = alwaysFalling && gyrus::decayEnvelope(i, sampleRate, t60Seconds) <
                                             gyrus::decayEnvelope(i - 1, sampleRate, t60Seconds);
    }
    REQUIRE(alwaysFalling);
}

TEST_CASE("makeDecayingNoiseKernel builds noise under a decaying envelope", "[kernel]") {
    SECTION("The kernel is never shorter than requested") {
        struct Case {
            double sampleRate;
            double seconds;
        };
        const Case cases[] = {{48000.0, 1.0},    {44100.0, 0.5},   {96000.0, 0.75},
                              {22050.0, 0.3333}, {8000.0, 0.0123}, {192000.0, 2.0}};

        for (const Case &testCase : cases) {
            INFO("sampleRate = " << testCase.sampleRate << ", seconds = " << testCase.seconds);
            const std::vector<float> kernel =
                gyrus::makeDecayingNoiseKernel(testCase.sampleRate, testCase.seconds, 0.5, 1);

            REQUIRE(kernel.size() ==
                    static_cast<size_t>(std::ceil(testCase.seconds * testCase.sampleRate)));
            REQUIRE(static_cast<double>(kernel.size()) / testCase.sampleRate >= testCase.seconds);
        }
    }

    SECTION("The same seed gives the same kernel and another seed a different one") {
        const std::vector<float> first = gyrus::makeDecayingNoiseKernel(48000.0, 0.1, 0.5, 7);
        const std::vector<float> same = gyrus::makeDecayingNoiseKernel(48000.0, 0.1, 0.5, 7);
        const std::vector<float> other = gyrus::makeDecayingNoiseKernel(48000.0, 0.1, 0.5, 8);

        REQUIRE(first == same);
        REQUIRE(first != other);
    }

    SECTION("The samples are uniform noise under the requested envelope") {
        const double sampleRate = 48000.0;
        const double t60Seconds = 0.8;
        const std::vector<float> kernel =
            gyrus::makeDecayingNoiseKernel(sampleRate, 1.0, t60Seconds, 99);

        // Dividing the envelope out must leave the noise: values in [-1, 1) with zero mean and a
        // mean square of 1/3, as for any uniform distribution on that interval.
        bool withinEnvelope = true;
        double sum = 0.0;
        double sumOfSquares = 0.0;
        double lowest = 0.0;
        double highest = 0.0;
        for (size_t i = 0; i < kernel.size(); ++i) {
            const double noise = kernel[i] / gyrus::decayEnvelope(i, sampleRate, t60Seconds);
            withinEnvelope = withinEnvelope && std::fabs(noise) <= 1.0 + 1e-6;
            sum += noise;
            sumOfSquares += noise * noise;
            lowest = std::min(lowest, noise);
            highest = std::max(highest, noise);
        }
        const double count = static_cast<double>(kernel.size());

        REQUIRE(withinEnvelope);
        REQUIRE(std::fabs(sum / count) < 0.02);
        REQUIRE_THAT(sumOfSquares / count, Catch::Matchers::WithinAbs(1.0 / 3.0, 0.02));
        REQUIRE(lowest < -0.9);
        REQUIRE(highest > 0.9);
    }

    SECTION("Invalid arguments are rejected") {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double infinity = std::numeric_limits<double>::infinity();

        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(0.0, 1.0, 0.5, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(-48000.0, 1.0, 0.5, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(nan, 1.0, 0.5, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(infinity, 1.0, 0.5, 1),
                          std::invalid_argument);

        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 0.0, 0.5, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, -1.0, 0.5, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, nan, 0.5, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, infinity, 0.5, 1),
                          std::invalid_argument);

        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 1.0, 0.0, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 1.0, -0.5, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 1.0, nan, 1),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 1.0, infinity, 1),
                          std::invalid_argument);

        // A billion seconds at 48 kHz would need hundreds of gigabytes.
        REQUIRE_THROWS_AS(gyrus::makeDecayingNoiseKernel(48000.0, 1e9, 0.5, 1),
                          std::invalid_argument);
    }
}

TEST_CASE("kernelL2Norm is the square root of the energy", "[kernel]") {
    const std::vector<float> kernel = {3.0f, -4.0f};

    REQUIRE_THAT(gyrus::kernelL2Norm(kernel.data(), kernel.size()),
                 Catch::Matchers::WithinAbs(5.0, 1e-12));
    REQUIRE(gyrus::kernelL2Norm(nullptr, 2) == 0.0);
    REQUIRE(gyrus::kernelL2Norm(kernel.data(), 0) == 0.0);
}

TEST_CASE("normalizeKernelL2 scales a kernel to unit energy", "[kernel]") {
    SECTION("Scales and keeps the shape of the kernel") {
        std::vector<float> kernel = {3.0f, -4.0f};

        REQUIRE(gyrus::normalizeKernelL2(kernel.data(), kernel.size()));

        REQUIRE_THAT(kernel[0], Catch::Matchers::WithinAbs(0.6f, 1e-6f));
        REQUIRE_THAT(kernel[1], Catch::Matchers::WithinAbs(-0.8f, 1e-6f));
        REQUIRE_THAT(gyrus::kernelL2Norm(kernel.data(), kernel.size()),
                     Catch::Matchers::WithinAbs(1.0, 1e-6));
    }

    SECTION("Refuses kernels it cannot scale and leaves them untouched") {
        std::vector<float> silent(4, 0.0f);
        REQUIRE_FALSE(gyrus::normalizeKernelL2(silent.data(), silent.size()));
        REQUIRE(std::all_of(silent.begin(), silent.end(), [](float v) { return v == 0.0f; }));

        std::vector<float> withNaN = {1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f};
        REQUIRE_FALSE(gyrus::normalizeKernelL2(withNaN.data(), withNaN.size()));
        REQUIRE(withNaN[0] == 1.0f);

        std::vector<float> withInfinity = {1.0f, std::numeric_limits<float>::infinity()};
        REQUIRE_FALSE(gyrus::normalizeKernelL2(withInfinity.data(), withInfinity.size()));
        REQUIRE(withInfinity[0] == 1.0f);

        REQUIRE_FALSE(gyrus::normalizeKernelL2(nullptr, 4));
        REQUIRE_FALSE(gyrus::normalizeKernelL2(silent.data(), 0));
    }
}

TEST_CASE("The default kernel lasts at least half a second at every sample rate", "[kernel]") {
    const double sampleRates[] = {8000.0,  11025.0, 22050.0, 32000.0,  44100.0,
                                  48000.0, 88200.0, 96000.0, 176400.0, 192000.0};

    for (double sampleRate : sampleRates) {
        INFO("sampleRate = " << sampleRate);
        const std::vector<float> kernel = gyrus::makeDefaultKernel(sampleRate);

        // The project requires kernels of at least 500 ms, whatever the sample rate.
        REQUIRE(static_cast<double>(kernel.size()) / sampleRate >= 0.5);
        REQUIRE_THAT(gyrus::kernelL2Norm(kernel.data(), kernel.size()),
                     Catch::Matchers::WithinAbs(1.0, 1e-6));
        REQUIRE(
            std::all_of(kernel.begin(), kernel.end(), [](float v) { return std::isfinite(v); }));
        // Cutting the kernel off is inaudible: its tail has already fallen by more than 60 dB.
        REQUIRE(gyrus::decayEnvelope(kernel.size() - 1, sampleRate,
                                     gyrus::kDefaultKernelT60Seconds) < 0.001);
    }
}

TEST_CASE("The default kernel is the same on every call", "[kernel]") {
    REQUIRE(gyrus::makeDefaultKernel(48000.0) == gyrus::makeDefaultKernel(48000.0));
    REQUIRE_THROWS_AS(gyrus::makeDefaultKernel(0.0), std::invalid_argument);
}

TEST_CASE("The engine reproduces the default kernel as the response to an impulse",
          "[kernel][convolution]") {
    const double sampleRate = 48000.0;
    const size_t blockSize = 64;
    const std::vector<float> kernel = gyrus::makeDefaultKernel(sampleRate);

    // An impulse followed by enough silence to flush the whole kernel out of the engine.
    std::vector<float> impulse((kernel.size() / blockSize + 2) * blockSize, 0.0f);
    impulse[0] = 1.0f;

    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernel.size(), blockSize);
    const std::vector<float> response = gyrus_test::streamThrough(engine, impulse, blockSize);

    double energy = 0.0;
    double largestDifference = 0.0;
    for (size_t i = 0; i < response.size(); ++i) {
        const float expected = i < kernel.size() ? kernel[i] : 0.0f;
        largestDifference = std::max(largestDifference, std::fabs(double{response[i]} - expected));
        energy += double{response[i]} * response[i];
    }

    REQUIRE(largestDifference < 1e-6);
    // Unit energy: the response to an impulse carries exactly the energy of the impulse.
    REQUIRE_THAT(energy, Catch::Matchers::WithinAbs(1.0, 1e-3));
}

TEST_CASE("The default kernel keeps the level of a broadband signal", "[kernel][convolution]") {
    const double sampleRate = 48000.0;
    const size_t blockSize = 64;
    const std::vector<float> kernel = gyrus::makeDefaultKernel(sampleRate);

    // Two seconds of full-scale white noise. The first second is left out of the measurement so
    // that the whole kernel is filled with signal and the output is stationary.
    const std::vector<float> input = gyrus_test::makeNoise(blockSize * 1500, 42);
    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernel.size(), blockSize);
    const std::vector<float> output = gyrus_test::streamThrough(engine, input, blockSize);

    const size_t skip = 48000;
    const double ratio = rmsLevel(output, skip) / rmsLevel(input, skip);

    // With unit energy, white noise comes out at the level it went in. The old kernel, scaled to
    // unit L1 norm, came out about 40 dB lower. Allow about 2 dB for the finite measurement.
    REQUIRE(ratio > 0.8);
    REQUIRE(ratio < 1.25);
}
