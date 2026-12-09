#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "gyrus/convolution/CascadeConvolutionEngine.h"
#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "gyrus/kernel/KernelUtils.h"
#include "gyrus/partitioning/UniformPartitioning.h"
#include "test_helpers.h"

namespace {

using Engine = gyrus::CascadeConvolutionEngine;
using Kernels = std::vector<std::vector<float>>;

// Maximum accepted error, relative to the peak of the reference output: the same tolerance as the
// accuracy tests of the single-kernel engine. A chain works in single precision and stays well
// below it; a wrap-around caused by a too short FFT or a misplaced partition gives errors of
// order 1, so this tolerance still catches every real bug.
constexpr double kTolerance = 1e-5;

/** @brief Initialize a cascade engine with kernels held in vectors (kept alive by the caller). */
void initializeWith(Engine &engine, const Kernels &kernels, size_t blockSize) {
    std::vector<Engine::StageKernel> stages;
    for (const std::vector<float> &kernel : kernels) {
        stages.push_back({kernel.data(), kernel.size()});
    }
    engine.initialize(stages, blockSize);
}

/** @brief Create noise kernels of the given sizes, each with its own seed. */
Kernels makeKernels(const std::vector<size_t> &sizes) {
    Kernels kernels;
    uint32_t seed = 1234;
    for (size_t size : sizes) {
        kernels.push_back(gyrus_test::makeNoise(size, seed++));
    }
    return kernels;
}

/**
 * @brief Noise followed by enough silence to flush the whole tail of the chain, so that the tail
 *        is checked as well as the part that overlaps the input.
 */
std::vector<float> noiseThenSilence(size_t blockSize, const Kernels &kernels, size_t noiseBlocks) {
    size_t kernelSamples = 0;
    for (const std::vector<float> &kernel : kernels) {
        kernelSamples += kernel.size();
    }
    const size_t flushBlocks = (kernelSamples + blockSize - 1) / blockSize + 1;

    std::vector<float> signal((noiseBlocks + flushBlocks) * blockSize, 0.0f);
    const std::vector<float> noise = gyrus_test::makeNoise(noiseBlocks * blockSize, 99);
    std::copy(noise.begin(), noise.end(), signal.begin());
    return signal;
}

/** @brief Feed a signal through an initialized cascade engine, one block at a time. */
std::vector<float> streamThrough(Engine &engine, const std::vector<float> &signal,
                                 size_t blockSize) {
    std::vector<float> output(signal.size(), 0.0f);
    for (size_t start = 0; start + blockSize <= signal.size(); start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }
    return output;
}

/**
 * @brief Reference for a chain: convolve the signal with each kernel in turn, directly and in
 *        double precision. The result has the same length as the signal.
 */
std::vector<double> referenceChain(const std::vector<float> &signal, const Kernels &kernels) {
    std::vector<double> current(signal.begin(), signal.end());
    for (const std::vector<float> &kernel : kernels) {
        std::vector<double> next(current.size(), 0.0);
        for (size_t n = 0; n < current.size(); ++n) {
            const size_t taps = std::min(kernel.size(), n + 1);
            double sum = 0.0;
            for (size_t k = 0; k < taps; ++k) {
                sum += static_cast<double>(kernel[k]) * current[n - k];
            }
            next[n] = sum;
        }
        current = std::move(next);
    }
    return current;
}

/**
 * @brief The same chain built from one single-kernel engine per kernel, with the output of each
 *        feeding the next. This is what two gyrus.conv~ objects connected in series do.
 */
std::vector<float> streamThroughSeries(const Kernels &kernels, const std::vector<float> &signal,
                                       size_t blockSize) {
    std::vector<std::unique_ptr<gyrus::OverlapAddConvolutionEngine>> engines;
    for (const std::vector<float> &kernel : kernels) {
        engines.push_back(std::make_unique<gyrus::OverlapAddConvolutionEngine>());
        engines.back()->initialize(kernel.data(), kernel.size(), blockSize);
    }

    std::vector<float> output(signal.size(), 0.0f);
    std::vector<float> current(blockSize);
    std::vector<float> next(blockSize);
    for (size_t start = 0; start + blockSize <= signal.size(); start += blockSize) {
        std::copy(signal.begin() + start, signal.begin() + start + blockSize, current.begin());
        for (const auto &engine : engines) {
            engine->process(current.data(), next.data(), blockSize);
            current.swap(next);
        }
        std::copy(current.begin(), current.end(), output.begin() + start);
    }
    return output;
}

/**
 * @brief Stream noise then silence through a new cascade engine and compare with the
 *        double-precision reference.
 * @return The error relative to the peak of the reference.
 */
double errorVersusReference(size_t blockSize, const std::vector<size_t> &kernelSizes,
                            size_t noiseBlocks) {
    const Kernels kernels = makeKernels(kernelSizes);
    const std::vector<float> signal = noiseThenSilence(blockSize, kernels, noiseBlocks);

    Engine engine;
    initializeWith(engine, kernels, blockSize);
    const std::vector<float> output = streamThrough(engine, signal, blockSize);

    return gyrus_test::relativeError(output, referenceChain(signal, kernels));
}

/**
 * @brief Stream noise then silence through a new cascade engine and through a series of
 *        single-kernel engines, and compare the two outputs.
 * @return The difference relative to the peak of the series output.
 */
double errorVersusSeries(size_t blockSize, const std::vector<size_t> &kernelSizes,
                         size_t noiseBlocks) {
    const Kernels kernels = makeKernels(kernelSizes);
    const std::vector<float> signal = noiseThenSilence(blockSize, kernels, noiseBlocks);

    Engine engine;
    initializeWith(engine, kernels, blockSize);
    const std::vector<float> cascade = streamThrough(engine, signal, blockSize);
    const std::vector<float> series = streamThroughSeries(kernels, signal, blockSize);

    return gyrus_test::relativeError(cascade, std::vector<double>(series.begin(), series.end()));
}

// Block sizes and kernel sizes of the two-kernel cases. The sizes are shorter than, equal to and
// just past one block, exact multiples of the block size and sizes that leave a partial last
// partition; the block sizes include powers of two and arbitrary values.
struct TwoKernelCase {
    size_t blockSize;
    size_t kernelSize1;
    size_t kernelSize2;
};

const TwoKernelCase kTwoKernelCases[] = {
    {64, 1, 1},      {64, 63, 64},     {64, 64, 65},     {64, 300, 129},
    {64, 1000, 500}, {128, 700, 1300}, {32, 257, 33},    {1, 20, 15},
    {2, 7, 5},       {3, 50, 40},      {7, 100, 31},     {100, 1, 250},
    {100, 750, 300}, {441, 2000, 900}, {64, 4800, 4800}, // 100 ms at 48 kHz for both kernels
};

} // namespace

TEST_CASE("The FFT size grows with the number of stages", "[cascade][fft]") {
    // Worked out by hand: one stage needs 2B-1 samples, two stages 3B-2, three stages 4B-3.
    REQUIRE(Engine::requiredFftSize(64, 1) == 128);   // 127 -> 128
    REQUIRE(Engine::requiredFftSize(64, 2) == 256);   // 190 -> 256
    REQUIRE(Engine::requiredFftSize(64, 3) == 256);   // 253 -> 256
    REQUIRE(Engine::requiredFftSize(64, 4) == 512);   // 316 -> 512
    REQUIRE(Engine::requiredFftSize(512, 1) == 1024); // 1023 -> 1024
    REQUIRE(Engine::requiredFftSize(512, 2) == 2048); // 1534 -> 2048
    REQUIRE(Engine::requiredFftSize(100, 1) == 256);  // 199 -> 256
    REQUIRE(Engine::requiredFftSize(100, 2) == 512);  // 298 -> 512
    REQUIRE(Engine::requiredFftSize(1, 1) == 4);      // 1 -> the minimum of 4
    REQUIRE(Engine::requiredFftSize(1, 5) == 4);
}

TEST_CASE("The FFT size is the smallest power of two that holds the whole chain",
          "[cascade][fft]") {
    for (size_t blockSize = 1; blockSize <= 300; ++blockSize) {
        for (size_t stages = 1; stages <= 6; ++stages) {
            INFO("blockSize = " << blockSize << ", stages = " << stages);
            const size_t needed = (stages + 1) * blockSize - stages;
            const size_t fftSize = Engine::requiredFftSize(blockSize, stages);

            REQUIRE(fftSize >= needed);
            REQUIRE(fftSize >= 4);
            REQUIRE((fftSize & (fftSize - 1)) == 0);         // a power of two
            REQUIRE((fftSize == 4 || fftSize / 2 < needed)); // and the smallest one
        }
    }
}

TEST_CASE("With one stage the FFT size is the one of the single-kernel engine", "[cascade][fft]") {
    const size_t blockSizes[] = {1, 2, 3, 5, 48, 64, 100, 128, 441, 512, 1000};

    for (size_t blockSize : blockSizes) {
        INFO("blockSize = " << blockSize);
        gyrus::PartitionConfig config;
        config.kernelSize = 1;
        config.blockSize = blockSize;
        config.sampleRate = 48000;
        config.maxPartitions = 0;
        gyrus::UniformPartitioning strategy;
        const gyrus::PartitionPlan plan = strategy.buildPlan(config);

        REQUIRE(Engine::requiredFftSize(blockSize, 1) == plan.partitions().front().fftSize);
    }
}

TEST_CASE("requiredFftSize rejects out-of-range arguments", "[cascade][fft][contract]") {
    REQUIRE_THROWS_AS(Engine::requiredFftSize(0, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(Engine::requiredFftSize(Engine::kMaxBlockSize + 1, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(Engine::requiredFftSize(64, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(Engine::requiredFftSize(64, Engine::kMaxStages + 1), std::invalid_argument);
    REQUIRE_NOTHROW(Engine::requiredFftSize(Engine::kMaxBlockSize, Engine::kMaxStages));
}

TEST_CASE("Two kernels in one FFT match the double-precision reference", "[cascade][accuracy]") {
    for (const TwoKernelCase &testCase : kTwoKernelCases) {
        INFO("blockSize = " << testCase.blockSize << ", kernels = " << testCase.kernelSize1
                            << " and " << testCase.kernelSize2);
        REQUIRE(errorVersusReference(testCase.blockSize,
                                     {testCase.kernelSize1, testCase.kernelSize2}, 4) < kTolerance);
    }
}

TEST_CASE("Two kernels in one FFT match two single-kernel engines in series", "[cascade][series]") {
    // This is the comparison of two gyrus.conv~ objects in series with one gyrus.conv2~.
    for (const TwoKernelCase &testCase : kTwoKernelCases) {
        INFO("blockSize = " << testCase.blockSize << ", kernels = " << testCase.kernelSize1
                            << " and " << testCase.kernelSize2);
        REQUIRE(errorVersusSeries(testCase.blockSize, {testCase.kernelSize1, testCase.kernelSize2},
                                  4) < kTolerance);
    }
}

TEST_CASE("One kernel behaves like the single-kernel engine", "[cascade][series]") {
    const struct {
        size_t blockSize;
        size_t kernelSize;
    } cases[] = {{64, 1}, {64, 64}, {64, 300}, {64, 1000}, {1, 20}, {3, 50}, {100, 750}};

    for (const auto &testCase : cases) {
        INFO("blockSize = " << testCase.blockSize << ", kernelSize = " << testCase.kernelSize);
        REQUIRE(errorVersusSeries(testCase.blockSize, {testCase.kernelSize}, 4) < kTolerance);
        REQUIRE(errorVersusReference(testCase.blockSize, {testCase.kernelSize}, 4) < kTolerance);
    }
}

TEST_CASE("Three kernels in one FFT match the double-precision reference", "[cascade][accuracy]") {
    const struct {
        size_t blockSize;
        std::vector<size_t> kernelSizes;
    } cases[] = {{64, {100, 70, 200}}, {48, {300, 500, 77}}, {1, {5, 6, 7}}, {7, {1, 8, 15}}};

    for (const auto &testCase : cases) {
        INFO("blockSize = " << testCase.blockSize << ", stages = " << testCase.kernelSizes.size());
        REQUIRE(errorVersusReference(testCase.blockSize, testCase.kernelSizes, 4) < kTolerance);
        REQUIRE(errorVersusSeries(testCase.blockSize, testCase.kernelSizes, 4) < kTolerance);
    }
}

TEST_CASE("Block sizes that are not a power of two work with two kernels", "[cascade][accuracy]") {
    const size_t blockSizes[] = {1, 3, 5, 48, 100, 441};

    for (size_t blockSize : blockSizes) {
        INFO("blockSize = " << blockSize);
        REQUIRE(errorVersusReference(blockSize, {500, 300}, 6) < kTolerance);
    }
}

TEST_CASE("Long streams wrap both delay lines many times", "[cascade][accuracy]") {
    // 7 and 11 partitions at a block size of 48, so each ring buffer wraps around many times
    // while the noise is streamed; the second case has 16 and 11 partitions.
    REQUIRE(errorVersusReference(48, {300, 500}, 100) < kTolerance);
    REQUIRE(errorVersusReference(64, {1000, 700}, 200) < kTolerance);
}

TEST_CASE("The default kernel of gyrus.conv~ twice matches the reference", "[cascade][accuracy]") {
    // The kernel of the Pure Data external, at a low sample rate to keep the reference fast.
    const std::vector<float> defaultKernel = gyrus::makeDefaultKernel(8000.0);
    const Kernels kernels = {defaultKernel, defaultKernel};
    const size_t blockSize = 64;
    const std::vector<float> signal = noiseThenSilence(blockSize, kernels, 4);

    Engine engine;
    initializeWith(engine, kernels, blockSize);
    const std::vector<float> output = streamThrough(engine, signal, blockSize);

    REQUIRE(gyrus_test::relativeError(output, referenceChain(signal, kernels)) < kTolerance);
}

TEST_CASE("An impulse reproduces the combined kernel and there is no latency",
          "[cascade][accuracy]") {
    const size_t blockSize = 64;

    // Ramps make every sample different, so a misplaced partition cannot go unnoticed.
    Kernels kernels(2);
    kernels[0].resize(300); // 5 partitions; the last one has only 44 samples
    kernels[1].resize(200); // 4 partitions; the last one has only 8 samples
    for (size_t i = 0; i < kernels[0].size(); ++i) {
        kernels[0][i] = static_cast<float>(i + 1) / 300.0f;
    }
    for (size_t i = 0; i < kernels[1].size(); ++i) {
        kernels[1][i] = 1.0f - 0.004f * static_cast<float>(i);
    }

    std::vector<float> signal(blockSize * 12, 0.0f);
    signal[0] = 1.0f;
    const std::vector<double> expected = referenceChain(signal, kernels);

    Engine engine;
    initializeWith(engine, kernels, blockSize);
    std::vector<float> output(signal.size(), 0.0f);

    // No latency: the very first block of output already holds the first samples of the
    // combined kernel, the product of the two first samples included.
    engine.process(signal.data(), output.data(), blockSize);
    const std::vector<float> firstBlock(output.begin(), output.begin() + blockSize);
    const std::vector<double> firstExpected(expected.begin(), expected.begin() + blockSize);
    REQUIRE(std::fabs(expected[0]) > 0.0);
    REQUIRE(gyrus_test::relativeError(firstBlock, firstExpected) < kTolerance);

    for (size_t start = blockSize; start + blockSize <= signal.size(); start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }
    REQUIRE(gyrus_test::relativeError(output, expected) < kTolerance);
}

TEST_CASE("In-place processing gives the same result", "[cascade][contract]") {
    const size_t blockSize = 64;
    const Kernels kernels = makeKernels({300, 200});
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 20, 5);

    Engine outOfPlaceEngine;
    initializeWith(outOfPlaceEngine, kernels, blockSize);
    const std::vector<float> outOfPlace = streamThrough(outOfPlaceEngine, signal, blockSize);

    Engine inPlaceEngine;
    initializeWith(inPlaceEngine, kernels, blockSize);
    std::vector<float> inPlace = signal;
    for (size_t start = 0; start + blockSize <= inPlace.size(); start += blockSize) {
        inPlaceEngine.process(inPlace.data() + start, inPlace.data() + start, blockSize);
    }

    REQUIRE(inPlace == outOfPlace);
}

TEST_CASE("reset() forgets the audio history but keeps the kernels", "[cascade][contract]") {
    const size_t blockSize = 64;
    const Kernels kernels = makeKernels({400, 250});
    const std::vector<float> noise = gyrus_test::makeNoise(blockSize * 10, 21);
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 20, 22);

    Engine used;
    initializeWith(used, kernels, blockSize);
    streamThrough(used, noise, blockSize); // leaves audio in both delay lines and in the tail
    used.reset();
    const std::vector<float> afterReset = streamThrough(used, signal, blockSize);

    Engine fresh;
    initializeWith(fresh, kernels, blockSize);
    const std::vector<float> fromScratch = streamThrough(fresh, signal, blockSize);

    REQUIRE(afterReset == fromScratch);
}

TEST_CASE("The cascade engine rejects use before initialization", "[cascade][contract]") {
    Engine engine;
    std::vector<float> input(64, 0.0f);
    std::vector<float> output(64, 0.0f);

    REQUIRE(engine.getNumStages() == 0);
    REQUIRE(engine.getBlockSize() == 0);
    REQUIRE(engine.getFftSize() == 0);
    REQUIRE_THROWS_AS(engine.getKernelSize(0), std::out_of_range);
    REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 64), std::logic_error);

    // Resetting an engine that was never initialized is harmless.
    REQUIRE_NOTHROW(engine.reset());
}

TEST_CASE("The cascade engine reports its configuration", "[cascade][contract]") {
    const Kernels kernels = makeKernels({300, 200});
    Engine engine;
    initializeWith(engine, kernels, 64);

    REQUIRE(engine.getNumStages() == 2);
    REQUIRE(engine.getBlockSize() == 64);
    REQUIRE(engine.getFftSize() == 256);
    REQUIRE(engine.getKernelSize(0) == 300);
    REQUIRE(engine.getKernelSize(1) == 200);
    REQUIRE_THROWS_AS(engine.getKernelSize(2), std::out_of_range);
}

TEST_CASE("The cascade engine rejects invalid arguments", "[cascade][contract]") {
    Engine engine;
    const std::vector<float> kernel(100, 0.5f);
    const std::vector<Engine::StageKernel> good = {{kernel.data(), kernel.size()}};

    SECTION("initialize()") {
        const std::vector<Engine::StageKernel> empty;
        const std::vector<Engine::StageKernel> nullKernel = {{nullptr, 100}};
        const std::vector<Engine::StageKernel> emptyKernel = {{kernel.data(), 0}};
        const std::vector<Engine::StageKernel> secondIsNull = {{kernel.data(), 100}, {nullptr, 5}};
        const std::vector<Engine::StageKernel> tooMany(Engine::kMaxStages + 1, good.front());

        REQUIRE_THROWS_AS(engine.initialize(empty, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(nullKernel, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(emptyKernel, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(secondIsNull, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(tooMany, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(good, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(good, Engine::kMaxBlockSize + 1),
                          std::invalid_argument);

        // None of the failed calls initialized the engine.
        REQUIRE(engine.getNumStages() == 0);
    }

    SECTION("process()") {
        engine.initialize(good, 64);
        std::vector<float> input(128, 0.0f);
        std::vector<float> output(128, 0.0f);

        REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 32), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 128), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(nullptr, output.data(), 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(input.data(), nullptr, 64), std::invalid_argument);
    }
}

TEST_CASE("A failed initialize leaves the cascade engine unchanged", "[cascade][contract]") {
    const size_t blockSize = 64;
    const Kernels kernels = makeKernels({500, 300});
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 12, 8);

    // Reference run: the same engine, never disturbed.
    Engine undisturbed;
    initializeWith(undisturbed, kernels, blockSize);
    const std::vector<float> expected = streamThrough(undisturbed, signal, blockSize);

    Engine engine;
    initializeWith(engine, kernels, blockSize);
    std::vector<float> output(signal.size(), 0.0f);
    const size_t half = signal.size() / 2;
    for (size_t start = 0; start < half; start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }

    // Failed re-initializations in the middle of the stream.
    const std::vector<Engine::StageKernel> nullKernel = {{nullptr, 100}};
    REQUIRE_THROWS_AS(engine.initialize(nullKernel, blockSize), std::invalid_argument);
    REQUIRE_THROWS_AS(engine.initialize({}, blockSize), std::invalid_argument);
    REQUIRE(engine.getNumStages() == 2);
    REQUIRE(engine.getBlockSize() == blockSize);

    for (size_t start = half; start + blockSize <= signal.size(); start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }
    REQUIRE(output == expected);
}

TEST_CASE("initialize() again replaces the kernels and the block size", "[cascade][contract]") {
    const Kernels first = makeKernels({300, 200});
    const Kernels second = makeKernels({90, 150, 40});
    const std::vector<float> signal = gyrus_test::makeNoise(100 * 30, 31);

    Engine engine;
    initializeWith(engine, first, 64);
    initializeWith(engine, second, 100);

    REQUIRE(engine.getNumStages() == 3);
    REQUIRE(engine.getBlockSize() == 100);

    Engine fresh;
    initializeWith(fresh, second, 100);
    REQUIRE(streamThrough(engine, signal, 100) == streamThrough(fresh, signal, 100));
}
