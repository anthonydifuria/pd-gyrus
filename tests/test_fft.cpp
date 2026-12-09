#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

#include "gyrus/fft/KissFFTWrapper.h"
#include "test_helpers.h"

TEST_CASE("KissFFTWrapper forward and inverse returns original signal", "[fft]") {
    size_t fftSize = 1024;
    gyrus::KissFFTWrapper fft(fftSize);

    // Create an impulse signal
    std::vector<float> input(fftSize, 0.0f);
    input[0] = 1.0f;

    size_t complexSize = fft.getComplexSize(fftSize);
    std::vector<std::complex<float>> freqData(complexSize);
    std::vector<float> output(fftSize, 0.0f);

    // Forward FFT
    fft.forward(input, freqData);

    // Inverse FFT
    fft.inverse(freqData, output);

    // Check if output matches input (within floating point tolerance)
    for (size_t i = 0; i < fftSize; ++i) {
        REQUIRE(std::abs(output[i] - input[i]) < 1e-5f);
    }
}
TEST_CASE("KissFFTWrapper round trip reproduces noise at several sizes", "[fft]") {
    // Powers of two, and even sizes that are not (KissFFT handles radix 3 and 5 as well).
    const size_t sizes[] = {2, 4, 6, 8, 10, 64, 128, 1000, 1024};

    for (size_t fftSize : sizes) {
        INFO("fftSize = " << fftSize);
        gyrus::KissFFTWrapper fft(fftSize);

        const std::vector<float> input = gyrus_test::makeNoise(fftSize, 17);
        std::vector<std::complex<float>> spectrum(fft.getComplexSize(fftSize));
        std::vector<float> output(fftSize, 0.0f);

        fft.forward(input, spectrum);
        fft.inverse(spectrum, output);

        for (size_t i = 0; i < fftSize; ++i) {
            REQUIRE(std::abs(output[i] - input[i]) < 1e-5f);
        }
    }
}

TEST_CASE("KissFFTWrapper spectrum of an impulse is flat", "[fft]") {
    const size_t fftSize = 64;
    gyrus::KissFFTWrapper fft(fftSize);

    std::vector<float> impulse(fftSize, 0.0f);
    impulse[0] = 1.0f;
    std::vector<std::complex<float>> spectrum(fft.getComplexSize(fftSize));

    fft.forward(impulse, spectrum);

    // An impulse at time 0 has the same unit magnitude and zero phase in every bin.
    REQUIRE(spectrum.size() == fftSize / 2 + 1);
    for (const std::complex<float> &bin : spectrum) {
        REQUIRE(std::abs(bin - std::complex<float>(1.0f, 0.0f)) < 1e-6f);
    }
}

TEST_CASE("KissFFTWrapper rejects invalid sizes and buffers", "[fft]") {
    SECTION("Invalid transform sizes") {
        REQUIRE_THROWS_AS(gyrus::KissFFTWrapper(0), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::KissFFTWrapper(1), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::KissFFTWrapper(3), std::invalid_argument);
        REQUIRE_THROWS_AS(gyrus::KissFFTWrapper(127), std::invalid_argument);
    }

    SECTION("Buffers of the wrong size") {
        gyrus::KissFFTWrapper fft(16);
        std::vector<float> time(16, 0.0f);
        std::vector<float> shortTime(8, 0.0f);
        std::vector<std::complex<float>> spectrum(9);
        std::vector<std::complex<float>> shortSpectrum(8);

        REQUIRE_THROWS_AS(fft.forward(shortTime, spectrum), std::invalid_argument);
        REQUIRE_THROWS_AS(fft.forward(time, shortSpectrum), std::invalid_argument);
        REQUIRE_THROWS_AS(fft.inverse(spectrum, shortTime), std::invalid_argument);
        REQUIRE_THROWS_AS(fft.inverse(shortSpectrum, time), std::invalid_argument);

        // Correctly sized buffers are accepted.
        REQUIRE_NOTHROW(fft.forward(time, spectrum));
        REQUIRE_NOTHROW(fft.inverse(spectrum, time));
    }
}
