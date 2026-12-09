#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <cmath>
#include <vector>

#include "gyrus/convolution/OverlapAddConvolutionEngine.h"

TEST_CASE("OverlapAddConvolutionEngine identity test (impulse response)", "[convolution]") {
    gyrus::OverlapAddConvolutionEngine engine;

    SECTION("Convolving with impulse returns original signal") {
        // Kernel is a single impulse: [1, 0, 0, 0, ...]
        const size_t kernelSize = 1;
        const size_t blockSize = 64;
        std::vector<float> kernel(kernelSize, 0.0f);
        kernel[0] = 1.0f; // Impulse at position 0

        engine.initialize(kernel.data(), kernelSize, blockSize);

        // Input: simple signal
        std::vector<float> input(blockSize);
        for (size_t i = 0; i < blockSize; ++i) {
            input[i] = static_cast<float>(i);
        }

        std::vector<float> output(blockSize, 0.0f);
        engine.process(input.data(), output.data(), blockSize);

        // Output should equal input (identity convolution)
        for (size_t i = 0; i < blockSize; ++i) {
            REQUIRE_THAT(output[i], Catch::Matchers::WithinAbs(input[i], 1e-5f));
        }
    }

    SECTION("Convolving with delay shifts signal") {
        // Kernel is a delayed impulse: [0, 0, 0, 1, 0, ...]
        const size_t kernelSize = 4;
        const size_t blockSize = 64;
        std::vector<float> kernel(kernelSize, 0.0f);
        kernel[3] = 1.0f; // Impulse at position 3 (3-sample delay)

        engine.initialize(kernel.data(), kernelSize, blockSize);

        // Input: impulse at position 0
        std::vector<float> input(blockSize, 0.0f);
        input[0] = 1.0f;

        std::vector<float> output(blockSize, 0.0f);
        engine.process(input.data(), output.data(), blockSize);

        // Output should have impulse at position 3
        REQUIRE_THAT(output[0], Catch::Matchers::WithinAbs(0.0f, 1e-5f));
        REQUIRE_THAT(output[1], Catch::Matchers::WithinAbs(0.0f, 1e-5f));
        REQUIRE_THAT(output[2], Catch::Matchers::WithinAbs(0.0f, 1e-5f));
        REQUIRE_THAT(output[3], Catch::Matchers::WithinAbs(1.0f, 1e-5f));
    }

    SECTION("Convolving with scaled impulse scales signal") {
        // Kernel: [2, 0, 0, ...]
        const size_t kernelSize = 1;
        const size_t blockSize = 64;
        std::vector<float> kernel(kernelSize, 0.0f);
        kernel[0] = 2.0f;

        engine.initialize(kernel.data(), kernelSize, blockSize);

        // Input: constant signal
        std::vector<float> input(blockSize, 1.0f);

        std::vector<float> output(blockSize, 0.0f);
        engine.process(input.data(), output.data(), blockSize);

        // Output should be 2x input
        for (size_t i = 0; i < blockSize; ++i) {
            REQUIRE_THAT(output[i], Catch::Matchers::WithinAbs(2.0f, 1e-5f));
        }
    }
}

TEST_CASE("OverlapAddConvolutionEngine multi-block processing", "[convolution]") {
    gyrus::OverlapAddConvolutionEngine engine;

    SECTION("Processing multiple blocks maintains state") {
        const size_t kernelSize = 1;
        const size_t blockSize = 32;
        std::vector<float> kernel(kernelSize, 1.0f);

        engine.initialize(kernel.data(), kernelSize, blockSize);

        // Process 3 blocks
        for (int block = 0; block < 3; ++block) {
            std::vector<float> input(blockSize, static_cast<float>(block + 1));
            std::vector<float> output(blockSize, 0.0f);

            engine.process(input.data(), output.data(), blockSize);

            // Each block should maintain its value (identity convolution)
            for (size_t i = 0; i < blockSize; ++i) {
                REQUIRE_THAT(output[i],
                             Catch::Matchers::WithinAbs(static_cast<float>(block + 1), 1e-5f));
            }
        }
    }
}

TEST_CASE("OverlapAddConvolutionEngine reset", "[convolution]") {
    gyrus::OverlapAddConvolutionEngine engine;

    const size_t kernelSize = 1;
    const size_t blockSize = 64;
    std::vector<float> kernel(kernelSize, 1.0f);

    engine.initialize(kernel.data(), kernelSize, blockSize);

    // Process some data
    std::vector<float> input(blockSize, 1.0f);
    std::vector<float> output(blockSize, 0.0f);
    engine.process(input.data(), output.data(), blockSize);

    // Reset
    engine.reset();

    // Process zeros
    std::vector<float> zeroInput(blockSize, 0.0f);
    std::vector<float> zeroOutput(blockSize, 0.0f);
    engine.process(zeroInput.data(), zeroOutput.data(), blockSize);

    // Output should be all zeros
    for (size_t i = 0; i < blockSize; ++i) {
        REQUIRE_THAT(zeroOutput[i], Catch::Matchers::WithinAbs(0.0f, 1e-5f));
    }
}

TEST_CASE("OverlapAddConvolutionEngine getters", "[convolution]") {
    gyrus::OverlapAddConvolutionEngine engine;

    const size_t kernelSize = 100;
    const size_t blockSize = 64;
    std::vector<float> kernel(kernelSize, 0.0f);
    kernel[0] = 1.0f;

    engine.initialize(kernel.data(), kernelSize, blockSize);

    REQUIRE(engine.getKernelSize() == kernelSize);
    REQUIRE(engine.getBlockSize() == blockSize);
}