#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gyrus/convolution/LiveKernelConvolutionEngine.h"
#include "test_helpers.h"

namespace {

using Engine = gyrus::LiveKernelConvolutionEngine;

/**
 * Reference for the engine, computed directly in double precision.
 *
 * Both streams are cut into blocks of blockSize samples. For block t, S_t is the sum over
 * i = 0 ... windowBlocks - 1 of the linear convolution of input block t - i with kernel block
 * t - windowBlocks + 1 + i (blocks before the start of a stream are silent). The output of block
 * t is the first blockSize samples of S_t plus the second blockSize samples of S_(t-1).
 */
std::vector<double> referenceLiveKernel(const std::vector<float> &signal,
                                        const std::vector<float> &kernelStream, size_t blockSize,
                                        size_t windowBlocks) {
    const size_t numBlocks = signal.size() / blockSize;
    std::vector<double> result(signal.size(), 0.0);
    std::vector<double> previousTail(blockSize, 0.0);

    for (size_t t = 0; t < numBlocks; ++t) {
        std::vector<double> sum(2 * blockSize, 0.0);
        for (size_t i = 0; i < windowBlocks; ++i) {
            if (t < i)
                continue; // the input block t - i does not exist
            const long kernelBlock =
                static_cast<long>(t) - static_cast<long>(windowBlocks) + 1 + static_cast<long>(i);
            if (kernelBlock < 0)
                continue; // the kernel block has not arrived yet: silent
            const size_t inputStart = (t - i) * blockSize;
            const size_t kernelStart = static_cast<size_t>(kernelBlock) * blockSize;
            for (size_t a = 0; a < blockSize; ++a) {
                for (size_t b = 0; b < blockSize; ++b) {
                    sum[a + b] += static_cast<double>(signal[inputStart + a]) *
                                  static_cast<double>(kernelStream[kernelStart + b]);
                }
            }
        }
        for (size_t n = 0; n < blockSize; ++n) {
            result[t * blockSize + n] = sum[n] + previousTail[n];
            previousTail[n] = sum[blockSize + n];
        }
    }
    return result;
}

/** Feed both streams through an initialized engine, one block at a time. */
std::vector<float> runEngine(Engine &engine, const std::vector<float> &signal,
                             const std::vector<float> &kernelStream, size_t blockSize) {
    std::vector<float> output(signal.size(), 0.0f);
    for (size_t start = 0; start + blockSize <= signal.size(); start += blockSize) {
        engine.process(signal.data() + start, kernelStream.data() + start, output.data() + start,
                       blockSize);
    }
    return output;
}

} // namespace

TEST_CASE("Live kernel engine matches a direct computation", "[live-kernel][accuracy]") {
    struct Config {
        size_t blockSize;
        size_t windowBlocks;
    };
    // Small and large windows, power-of-two and odd block sizes, and a block of a single sample.
    const Config configs[] = {{1, 1},  {1, 7},   {16, 1},  {16, 2},
                              {64, 5}, {64, 16}, {100, 3}, {37, 9}};

    for (const Config &config : configs) {
        INFO("blockSize " << config.blockSize << ", windowBlocks " << config.windowBlocks);
        const size_t numBlocks = config.windowBlocks * 2 + 6;
        const std::vector<float> signal = gyrus_test::makeNoise(config.blockSize * numBlocks, 101);
        const std::vector<float> kernelStream =
            gyrus_test::makeNoise(config.blockSize * numBlocks, 202);

        Engine engine;
        engine.initialize(config.blockSize, config.windowBlocks);
        const std::vector<float> output = runEngine(engine, signal, kernelStream, config.blockSize);

        const std::vector<double> expected =
            referenceLiveKernel(signal, kernelStream, config.blockSize, config.windowBlocks);
        REQUIRE(gyrus_test::relativeError(output, expected) < 2e-5);
    }
}

TEST_CASE("A kernel stream that never changes behaves like a fixed kernel",
          "[live-kernel][accuracy]") {
    const size_t blockSize = 64;
    const size_t windowBlocks = 6;
    const size_t numBlocks = 30;

    // The kernel stream repeats one block, so once the window is full the kernel is that block
    // repeated windowBlocks times and it no longer changes.
    const std::vector<float> oneBlock = gyrus_test::makeNoise(blockSize, 5);
    std::vector<float> kernelStream;
    std::vector<float> fixedKernel;
    for (size_t t = 0; t < numBlocks; ++t) {
        kernelStream.insert(kernelStream.end(), oneBlock.begin(), oneBlock.end());
    }
    for (size_t p = 0; p < windowBlocks; ++p) {
        fixedKernel.insert(fixedKernel.end(), oneBlock.begin(), oneBlock.end());
    }
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * numBlocks, 6);

    Engine engine;
    engine.initialize(blockSize, windowBlocks);
    const std::vector<float> output = runEngine(engine, signal, kernelStream, blockSize);
    const std::vector<double> expected = gyrus_test::directConvolution(signal, fixedKernel);

    // The first windowBlocks blocks are the warm-up (a part of the kernel has not arrived yet).
    // From the next one on, the result is the fixed convolution.
    const size_t from = windowBlocks * blockSize;
    const std::vector<float> outputTail(output.begin() + static_cast<std::ptrdiff_t>(from),
                                        output.end());
    const std::vector<double> expectedTail(expected.begin() + static_cast<std::ptrdiff_t>(from),
                                           expected.end());
    REQUIRE(gyrus_test::relativeError(outputTail, expectedTail) < 2e-5);
}

TEST_CASE("A kernel block counts from the block in which it arrives", "[live-kernel][accuracy]") {
    const size_t blockSize = 32;
    const size_t windowBlocks = 4;
    const size_t numBlocks = 8;
    const size_t kernelOffset = 5; // position of the kernel impulse inside its block

    // An impulse at the very start of the input, and an impulse in the kernel stream in block
    // windowBlocks - 1. In the kernel window of that block the impulse is the newest sample, in
    // the last partition, which acts on the input of windowBlocks - 1 blocks earlier: the first
    // block. The product is an impulse kernelOffset samples into the block where the kernel
    // arrives, with no extra delay.
    std::vector<float> signal(blockSize * numBlocks, 0.0f);
    std::vector<float> kernelStream(blockSize * numBlocks, 0.0f);
    signal[0] = 1.0f;
    kernelStream[(windowBlocks - 1) * blockSize + kernelOffset] = 1.0f;

    Engine engine;
    engine.initialize(blockSize, windowBlocks);
    const std::vector<float> output = runEngine(engine, signal, kernelStream, blockSize);

    const size_t impulseAt = (windowBlocks - 1) * blockSize + kernelOffset;
    for (size_t i = 0; i < output.size(); ++i) {
        INFO("sample " << i);
        REQUIRE(std::fabs(output[i] - (i == impulseAt ? 1.0f : 0.0f)) < 1e-5f);
    }
}

TEST_CASE("A silent kernel stream gives silence", "[live-kernel][accuracy]") {
    const size_t blockSize = 64;
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 20, 31);
    const std::vector<float> silence(signal.size(), 0.0f);

    Engine engine;
    engine.initialize(blockSize, 8);
    const std::vector<float> output = runEngine(engine, signal, silence, blockSize);

    for (float sample : output) {
        REQUIRE(std::fabs(sample) < 1e-7f);
    }
}

TEST_CASE("Live kernel engine rejects use before initialization", "[live-kernel][contract]") {
    Engine engine;
    std::vector<float> block(64, 0.0f);

    REQUIRE(engine.getBlockSize() == 0);
    REQUIRE(engine.getWindowBlocks() == 0);
    REQUIRE(engine.getWindowSize() == 0);
    REQUIRE(engine.getFftSize() == 0);
    REQUIRE_THROWS_AS(engine.process(block.data(), block.data(), block.data(), 64),
                      std::logic_error);

    // Resetting an engine that was never initialized is harmless.
    REQUIRE_NOTHROW(engine.reset());
}

TEST_CASE("Live kernel engine rejects invalid arguments", "[live-kernel][contract]") {
    Engine engine;

    SECTION("initialize()") {
        REQUIRE_THROWS_AS(engine.initialize(0, 4), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(64, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(Engine::kMaxBlockSize + 1, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(64, Engine::kMaxWindowBlocks + 1),
                          std::invalid_argument);
    }

    SECTION("a window that needs too much memory is refused before anything is allocated") {
        REQUIRE_THROWS_AS(engine.initialize(Engine::kMaxBlockSize, Engine::kMaxWindowBlocks),
                          std::invalid_argument);
        REQUIRE(engine.getBlockSize() == 0);
    }

    SECTION("process()") {
        engine.initialize(64, 4);
        std::vector<float> in(128, 0.0f);
        std::vector<float> kernel(128, 0.0f);
        std::vector<float> out(128, 0.0f);

        REQUIRE_THROWS_AS(engine.process(in.data(), kernel.data(), out.data(), 32),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(in.data(), kernel.data(), out.data(), 128),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(nullptr, kernel.data(), out.data(), 64),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(in.data(), nullptr, out.data(), 64),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(in.data(), kernel.data(), nullptr, 64),
                          std::invalid_argument);
    }
}

TEST_CASE("A failed initialize leaves the live kernel engine unchanged",
          "[live-kernel][contract]") {
    const size_t blockSize = 64;
    const size_t windowBlocks = 5;
    const size_t numBlocks = 16;
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * numBlocks, 41);
    const std::vector<float> kernelStream = gyrus_test::makeNoise(blockSize * numBlocks, 42);

    Engine engine;
    engine.initialize(blockSize, windowBlocks);

    std::vector<float> output(signal.size(), 0.0f);
    const size_t half = numBlocks / 2 * blockSize;
    for (size_t start = 0; start < half; start += blockSize) {
        engine.process(signal.data() + start, kernelStream.data() + start, output.data() + start,
                       blockSize);
    }

    // A failing re-initialization reports the error and changes nothing...
    REQUIRE_THROWS_AS(engine.initialize(0, windowBlocks), std::invalid_argument);
    REQUIRE(engine.getBlockSize() == blockSize);
    REQUIRE(engine.getWindowBlocks() == windowBlocks);

    // ...so the second half of the streams continues without any discontinuity.
    for (size_t start = half; start < signal.size(); start += blockSize) {
        engine.process(signal.data() + start, kernelStream.data() + start, output.data() + start,
                       blockSize);
    }
    const std::vector<double> expected =
        referenceLiveKernel(signal, kernelStream, blockSize, windowBlocks);
    REQUIRE(gyrus_test::relativeError(output, expected) < 2e-5);
}

TEST_CASE("Reset forgets the history but keeps the settings", "[live-kernel][contract]") {
    const size_t blockSize = 64;
    const size_t windowBlocks = 4;
    const size_t numBlocks = 12;
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * numBlocks, 51);
    const std::vector<float> kernelStream = gyrus_test::makeNoise(blockSize * numBlocks, 52);
    const std::vector<float> other = gyrus_test::makeNoise(blockSize * numBlocks, 53);

    Engine engine;
    engine.initialize(blockSize, windowBlocks);
    runEngine(engine, other, other, blockSize); // fill the window with unrelated audio

    engine.reset();
    REQUIRE(engine.getBlockSize() == blockSize);
    REQUIRE(engine.getWindowBlocks() == windowBlocks);

    // After a reset the engine behaves exactly like a new one.
    const std::vector<float> output = runEngine(engine, signal, kernelStream, blockSize);
    const std::vector<double> expected =
        referenceLiveKernel(signal, kernelStream, blockSize, windowBlocks);
    REQUIRE(gyrus_test::relativeError(output, expected) < 2e-5);
}

TEST_CASE("In-place processing gives the same result as separate buffers",
          "[live-kernel][contract]") {
    const size_t blockSize = 64;
    const size_t windowBlocks = 5;
    const size_t numBlocks = 14;
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * numBlocks, 61);
    const std::vector<float> kernelStream = gyrus_test::makeNoise(blockSize * numBlocks, 62);

    Engine separate;
    separate.initialize(blockSize, windowBlocks);
    const std::vector<float> expected = runEngine(separate, signal, kernelStream, blockSize);

    SECTION("output is the signal buffer") {
        Engine engine;
        engine.initialize(blockSize, windowBlocks);
        std::vector<float> buffer = signal;
        for (size_t start = 0; start < buffer.size(); start += blockSize) {
            engine.process(buffer.data() + start, kernelStream.data() + start,
                           buffer.data() + start, blockSize);
        }
        REQUIRE(buffer == expected);
    }

    SECTION("output is the kernel buffer") {
        Engine engine;
        engine.initialize(blockSize, windowBlocks);
        std::vector<float> buffer = kernelStream;
        for (size_t start = 0; start < buffer.size(); start += blockSize) {
            engine.process(signal.data() + start, buffer.data() + start, buffer.data() + start,
                           blockSize);
        }
        REQUIRE(buffer == expected);
    }
}

TEST_CASE("Samples that are not finite are treated as silence", "[live-kernel][contract]") {
    const size_t blockSize = 64;
    const size_t windowBlocks = 4;
    const size_t numBlocks = 12;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * numBlocks, 71);
    const std::vector<float> kernelStream = gyrus_test::makeNoise(blockSize * numBlocks, 72);

    std::vector<float> dirtySignal = signal;
    std::vector<float> dirtyKernel = kernelStream;
    std::vector<float> cleanSignal = signal;
    std::vector<float> cleanKernel = kernelStream;
    dirtySignal[10] = nan;
    dirtySignal[200] = inf;
    dirtyKernel[300] = -inf;
    dirtyKernel[400] = nan;
    cleanSignal[10] = 0.0f;
    cleanSignal[200] = 0.0f;
    cleanKernel[300] = 0.0f;
    cleanKernel[400] = 0.0f;

    Engine dirtyEngine;
    dirtyEngine.initialize(blockSize, windowBlocks);
    const std::vector<float> dirtyOutput =
        runEngine(dirtyEngine, dirtySignal, dirtyKernel, blockSize);

    Engine cleanEngine;
    cleanEngine.initialize(blockSize, windowBlocks);
    const std::vector<float> cleanOutput =
        runEngine(cleanEngine, cleanSignal, cleanKernel, blockSize);

    for (float sample : dirtyOutput) {
        REQUIRE(std::isfinite(sample));
    }
    REQUIRE(dirtyOutput == cleanOutput);
}
