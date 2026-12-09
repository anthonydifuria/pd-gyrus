#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "gyrus/convolution/OverlapAddConvolutionEngine.h"
#include "test_helpers.h"

TEST_CASE("Engine rejects use before initialization", "[convolution][contract]") {
    gyrus::OverlapAddConvolutionEngine engine;
    std::vector<float> input(64, 0.0f);
    std::vector<float> output(64, 0.0f);

    REQUIRE(engine.getKernelSize() == 0);
    REQUIRE(engine.getBlockSize() == 0);
    REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 64), std::logic_error);

    // Resetting an engine that was never initialized is harmless.
    REQUIRE_NOTHROW(engine.reset());
}

TEST_CASE("Engine rejects invalid arguments", "[convolution][contract]") {
    gyrus::OverlapAddConvolutionEngine engine;
    const std::vector<float> kernel(100, 0.5f);

    SECTION("initialize()") {
        REQUIRE_THROWS_AS(engine.initialize(nullptr, 100, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(kernel.data(), 0, 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.initialize(kernel.data(), 100, 0), std::invalid_argument);
    }

    SECTION("process()") {
        engine.initialize(kernel.data(), kernel.size(), 64);
        std::vector<float> input(128, 0.0f);
        std::vector<float> output(128, 0.0f);

        REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 32), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(input.data(), output.data(), 128), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(nullptr, output.data(), 64), std::invalid_argument);
        REQUIRE_THROWS_AS(engine.process(input.data(), nullptr, 64), std::invalid_argument);
    }
}

TEST_CASE("A failed initialize leaves the engine unchanged", "[convolution][contract]") {
    const size_t blockSize = 64;
    const std::vector<float> kernel = gyrus_test::makeNoise(500, 7);
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 12, 8);

    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernel.size(), blockSize);

    std::vector<float> output(signal.size(), 0.0f);
    const size_t half = signal.size() / 2;

    // Process the first half of the stream.
    for (size_t start = 0; start < half; start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }

    // A failing re-initialization must report the error and change nothing...
    REQUIRE_THROWS_AS(engine.initialize(kernel.data(), kernel.size(), 0), std::invalid_argument);
    REQUIRE(engine.getBlockSize() == blockSize);
    REQUIRE(engine.getKernelSize() == kernel.size());

    // ...so the second half of the stream continues without any discontinuity.
    for (size_t start = half; start < signal.size(); start += blockSize) {
        engine.process(signal.data() + start, output.data() + start, blockSize);
    }
    REQUIRE(gyrus_test::relativeError(output, gyrus_test::directConvolution(signal, kernel)) <
            1e-5);
}

TEST_CASE("In-place processing gives the same result as separate buffers",
          "[convolution][contract]") {
    const size_t blockSize = 64;
    const std::vector<float> kernel = gyrus_test::makeNoise(700, 21); // 11 partitions
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 12, 22);

    // Reference: separate input and output buffers.
    gyrus::OverlapAddConvolutionEngine separateEngine;
    separateEngine.initialize(kernel.data(), kernel.size(), blockSize);
    const std::vector<float> expected =
        gyrus_test::streamThrough(separateEngine, signal, blockSize);

    // Same stream, but every block is processed in place.
    gyrus::OverlapAddConvolutionEngine inPlaceEngine;
    inPlaceEngine.initialize(kernel.data(), kernel.size(), blockSize);
    std::vector<float> actual;
    for (size_t start = 0; start < signal.size(); start += blockSize) {
        std::vector<float> buffer(signal.begin() + start, signal.begin() + start + blockSize);
        inPlaceEngine.process(buffer.data(), buffer.data(), blockSize);
        actual.insert(actual.end(), buffer.begin(), buffer.end());
    }

    // Both paths run the same arithmetic, so the results are identical bit for bit.
    REQUIRE(actual.size() == expected.size());
    REQUIRE(std::equal(actual.begin(), actual.end(), expected.begin()));
}

TEST_CASE("initialize() discards the state left by earlier use", "[convolution][contract]") {
    gyrus::OverlapAddConvolutionEngine engine;

    // Use the engine with one kernel and block size, leaving history behind.
    const std::vector<float> firstKernel = gyrus_test::makeNoise(500, 1);
    engine.initialize(firstKernel.data(), firstKernel.size(), 64);
    gyrus_test::streamThrough(engine, gyrus_test::makeNoise(64 * 10, 2), 64);

    // Re-initialize with a different kernel and a different block size.
    const std::vector<float> secondKernel = gyrus_test::makeNoise(130, 3);
    const size_t secondBlockSize = 128;
    engine.initialize(secondKernel.data(), secondKernel.size(), secondBlockSize);
    REQUIRE(engine.getKernelSize() == secondKernel.size());
    REQUIRE(engine.getBlockSize() == secondBlockSize);

    const std::vector<float> signal = gyrus_test::makeNoise(secondBlockSize * 6, 4);
    const std::vector<float> output = gyrus_test::streamThrough(engine, signal, secondBlockSize);
    REQUIRE(gyrus_test::relativeError(output, gyrus_test::directConvolution(signal, secondKernel)) <
            1e-5);

    // Initializing again with the same parameters must also start from silence.
    engine.initialize(secondKernel.data(), secondKernel.size(), secondBlockSize);
    const std::vector<float> silence(secondBlockSize * 6, 0.0f);
    const std::vector<float> quiet = gyrus_test::streamThrough(engine, silence, secondBlockSize);
    REQUIRE(std::all_of(quiet.begin(), quiet.end(), [](float sample) { return sample == 0.0f; }));
}

TEST_CASE("reset() clears the history of a multi-partition kernel", "[convolution][contract]") {
    const size_t blockSize = 64;
    const std::vector<float> kernel = gyrus_test::makeNoise(500, 31); // 8 partitions
    const std::vector<float> signal = gyrus_test::makeNoise(blockSize * 10, 32);

    gyrus::OverlapAddConvolutionEngine engine;
    engine.initialize(kernel.data(), kernel.size(), blockSize);
    const std::vector<float> firstRun = gyrus_test::streamThrough(engine, signal, blockSize);

    // Without the reset, the tail of the signal above would keep ringing through the silence.
    engine.reset();
    const std::vector<float> silence(blockSize * 10, 0.0f);
    const std::vector<float> afterReset = gyrus_test::streamThrough(engine, silence, blockSize);
    REQUIRE(std::all_of(afterReset.begin(), afterReset.end(),
                        [](float sample) { return sample == 0.0f; }));

    // A reset engine behaves exactly like a new one.
    engine.reset();
    const std::vector<float> secondRun = gyrus_test::streamThrough(engine, signal, blockSize);
    REQUIRE(std::equal(secondRun.begin(), secondRun.end(), firstRun.begin()));
}
