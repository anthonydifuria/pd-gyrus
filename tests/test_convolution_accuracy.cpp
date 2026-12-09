#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <vector>

#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "test_helpers.h"

namespace {

// Maximum accepted error, relative to the peak of the reference output. The engine works in
// single precision and typically stays below 1e-6; a misplaced partition or a lost tail causes
// errors of order 1, so this tolerance still catches every real bug.
constexpr double kTolerance = 1e-5;

/**
 * @brief Stream noise followed by silence through a new engine and compare with the reference.
 *
 * The silence is long enough to flush the whole tail of the convolution, so the tail is checked
 * as well as the part that overlaps the input.
 * @param blockSize Block size of the engine.
 * @param kernelSize Number of kernel samples (random noise).
 * @param noiseBlocks Number of blocks of random input that precede the silence.
 * @return The error relative to a direct convolution.
 */
double errorForNoiseThenSilence(size_t blockSize, size_t kernelSize, size_t noiseBlocks) {
    const size_t kernelBlocks = (kernelSize + blockSize - 1) / blockSize;
    const size_t totalBlocks = noiseBlocks + kernelBlocks + 1;

    const std::vector<float> kernel = gyrus_test::makeNoise(kernelSize, 1234);
    const std::vector<float> noise = gyrus_test::makeNoise(noiseBlocks * blockSize, 99);
    std::vector<float> signal(totalBlocks * blockSize, 0.0f);
    std::copy(noise.begin(), noise.end(), signal.begin());

    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernel.size(), blockSize);
    const std::vector<float> output = gyrus_test::streamThrough(engine, signal, blockSize);

    return gyrus_test::relativeError(output, gyrus_test::directConvolution(signal, kernel));
}

} // namespace

TEST_CASE("Engine output matches direct convolution", "[convolution][accuracy]") {
    struct Case {
        size_t blockSize;
        size_t kernelSize;
    };

    // Kernel sizes shorter than, equal to and just past one block; exact multiples of the block
    // size and sizes that leave a partial last partition; up to hundreds of partitions. Block
    // sizes include powers of two and arbitrary values.
    const Case cases[] = {
        {64, 1},      {64, 63},     {64, 64},    {64, 65},   {64, 128},  {64, 300},
        {64, 1000},   {128, 5000},  {32, 257},   {16, 3000}, {1, 20},    {2, 7},
        {3, 50},      {7, 100},     {100, 1},    {100, 100}, {100, 750}, {441, 2000},
        {600, 10000}, {1000, 3000}, {64, 24000}, // the configuration of the default kernel in the
                                                 // Pure Data external
    };

    for (const Case &testCase : cases) {
        INFO("blockSize = " << testCase.blockSize << ", kernelSize = " << testCase.kernelSize);
        REQUIRE(errorForNoiseThenSilence(testCase.blockSize, testCase.kernelSize, 4) < kTolerance);
    }
}

TEST_CASE("Block sizes that are not a power of two work", "[convolution][accuracy]") {
    // Odd sizes hosts other than Pd may use (for example 10 ms at 44.1 kHz) and very small blocks.
    const size_t blockSizes[] = {1, 3, 5, 48, 100, 441};

    for (size_t blockSize : blockSizes) {
        INFO("blockSize = " << blockSize);
        REQUIRE(errorForNoiseThenSilence(blockSize, 1500, 6) < kTolerance);
    }
}

TEST_CASE("Long streams wrap the delay line many times", "[convolution][accuracy]") {
    // The kernel has 11 and 16 partitions, so the frequency-domain delay line wraps around
    // about nine and thirteen times while the noise is streamed.
    REQUIRE(errorForNoiseThenSilence(48, 500, 100) < kTolerance);
    REQUIRE(errorForNoiseThenSilence(64, 1000, 200) < kTolerance);
}

TEST_CASE("An impulse reproduces the kernel across partition boundaries",
          "[convolution][accuracy]") {
    const size_t blockSize = 64;
    const size_t kernelSize = 300; // 5 partitions; the last one has only 44 samples

    // A ramp makes every sample different, so a misplaced partition cannot go unnoticed.
    std::vector<float> kernel(kernelSize);
    for (size_t i = 0; i < kernelSize; ++i) {
        kernel[i] = static_cast<float>(i + 1);
    }

    std::vector<float> signal(blockSize * 8, 0.0f);
    signal[0] = 1.0f;

    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernelSize, blockSize);
    const std::vector<float> output = gyrus_test::streamThrough(engine, signal, blockSize);

    // The response to a unit impulse is the kernel itself, followed by silence.
    std::vector<double> expected(signal.size(), 0.0);
    for (size_t i = 0; i < kernelSize; ++i) {
        expected[i] = kernel[i];
    }
    REQUIRE(gyrus_test::relativeError(output, expected) < kTolerance);
}
