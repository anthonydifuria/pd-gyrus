#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "gyrus/convolution/NetworkConvolutionEngine.h"
#include "test_helpers.h"

namespace {

using Engine = gyrus::NetworkConvolutionEngine;
constexpr size_t kOutputs = Engine::kNumOutputs;

// Index of each output in the array that process() fills.
constexpr size_t kConv1 = 0;
constexpr size_t kConv2 = 1;
constexpr size_t kWet = 2;
constexpr size_t kConv4 = 3;
constexpr size_t kConv5 = 4;

// Maximum accepted error, relative to the peak of the reference output (see relativeError()). The
// engine works in single precision and stays well below it; a misplaced partition, a loop with
// the wrong delay or a wrong sign gives errors of order 1e-2 or more.
constexpr double kTolerance = 1e-5;

/** @brief The four coefficients of one block. */
struct Gains {
    float g1 = 0.0f;
    float g2 = 0.0f;
    float g4 = 0.0f;
    float g5 = 0.0f;
};

using Outputs = std::array<std::vector<float>, kOutputs>;

/** @brief Run an initialized engine over a whole signal, one block at a time. */
Outputs runEngine(Engine &engine, const std::vector<float> &input,
                  const std::vector<float> &kernelInput, const std::vector<Gains> &gains) {
    const size_t blockSize = engine.getBlockSize();
    const size_t numBlocks = input.size() / blockSize;

    Outputs outputs;
    for (std::vector<float> &output : outputs)
        output.assign(input.size(), 0.0f);

    for (size_t t = 0; t < numBlocks; ++t) {
        const Gains &g = gains[std::min(t, gains.size() - 1)];
        engine.setCoefficients(g.g1, g.g2, g.g4, g.g5);

        float *pointers[kOutputs];
        for (size_t k = 0; k < kOutputs; ++k)
            pointers[k] = outputs[k].data() + t * blockSize;
        const float *kernelBlock =
            kernelInput.empty() ? nullptr : kernelInput.data() + t * blockSize;
        engine.process(input.data() + t * blockSize, kernelBlock, pointers, blockSize);
    }
    return outputs;
}

/**
 * @brief The same network computed directly, in double precision, in the time domain.
 *
 * It follows the equations of the engine's documentation block by block, but with plain loops
 * instead of FFTs and rings: pieces are vectors of N samples, a product of spectra is a circular
 * convolution of length N, and the audio is the overlap-add of the pieces. The window of every
 * convolution is written out with explicit block indices.
 */
class NetworkOracle {
  public:
    using Piece = std::vector<double>;

    NetworkOracle(size_t blockSize, size_t fftSize, size_t partitions, bool stream,
                  const std::vector<float> &kernel)
        : m_blockSize(blockSize), m_fftSize(fftSize), m_partitions(static_cast<long>(partitions)),
          m_stream(stream), m_zero(fftSize, 0.0) {
        if (!stream) {
            for (size_t p = 0; p < partitions; ++p) {
                Piece piece = m_zero;
                for (size_t i = 0; i < blockSize; ++i) {
                    const size_t index = p * blockSize + i;
                    if (index < kernel.size())
                        piece[i] = static_cast<double>(kernel[index]);
                }
                m_kernel.push_back(piece);
            }
            m_kernelWindow.assign(partitions, m_zero);
        }
    }

    /** @brief Process the block that starts at sample `offset` of the signals. */
    void processBlock(const std::vector<float> &input, const std::vector<float> &kernelInput,
                      size_t offset, const Gains &gains) {
        const long t = static_cast<long>(m_x.size());
        const long P = m_partitions;
        const double g1 = static_cast<double>(gains.g1);
        const double g2 = static_cast<double>(gains.g2);
        const double g4 = static_cast<double>(gains.g4);
        const double g5 = gains.g5;

        // IN, and KERNEL in stream mode.
        m_x.push_back(block(input, offset));
        if (m_stream)
            m_q.push_back(block(kernelInput, offset));

        // CONV1(IN, A1) and A1: the pieces of A1 are those up to the previous block.
        const Piece c1 = rolling(m_x, t, m_a1, t - 1);
        m_a1.push_back(sum(m_x[static_cast<size_t>(t)], c1, g1));

        // CONV2(IN, WET) and A2.
        const Piece c2 = rolling(m_x, t, m_w, t - 1);
        m_a2.push_back(sum(m_a1.back(), c2, g2));

        Piece c4;
        Piece c5;
        if (m_stream) {
            c5 = rolling(m_b1, t - 1, m_q, t);
            m_b1.push_back(sum(m_q[static_cast<size_t>(t)], c5, g5));
            c4 = rolling(m_w, t - 1, m_q, t);
            m_d.push_back(sum(m_b1.back(), c4, g4));
        } else {
            // B1 starts again when g5 changes.
            if (!m_lastG5Valid) {
                m_lastG5 = gains.g5;
                m_lastG5Valid = true;
            } else if (gains.g5 != m_lastG5) {
                m_lastG5 = gains.g5;
                m_bTime = 0;
                m_b1.clear();
            }
            c5 = fixedKernel(m_b1, m_bTime - 1, m_kernel);
            const Piece &base = m_bTime < P ? m_kernel[static_cast<size_t>(m_bTime)] : m_zero;
            m_b1.push_back(sum(base, c5, g5));
            if (m_bTime < P)
                m_kernelWindow[static_cast<size_t>(m_bTime)] = m_b1.back();
            ++m_bTime;

            c4 = fixedKernel(m_w, t - 1, m_kernel);
            m_d.push_back(sum(m_zero, c4, g4));
        }

        // CONV3(A2, B2) = WET.
        Piece c3 = rolling(m_a2, t, m_d, t);
        if (!m_stream)
            c3 = sum(c3, fixedKernel(m_a2, t, m_kernelWindow), 1.0);
        m_w.push_back(c3);

        place(0, c1, t);
        place(1, c2, t);
        place(2, c3, t);
        place(3, c4, t);
        place(4, c5, t);
    }

    /** @brief Audio of output k (0 = CONV1, 1 = CONV2, 2 = WET, 3 = CONV4, 4 = CONV5). */
    std::vector<double> audio(size_t k, size_t numSamples) const {
        std::vector<double> result = m_audio[k];
        result.resize(numSamples, 0.0);
        return result;
    }

  private:
    Piece block(const std::vector<float> &signal, size_t offset) const {
        Piece piece = m_zero;
        for (size_t i = 0; i < m_blockSize; ++i)
            piece[i] = static_cast<double>(signal[offset + i]);
        return piece;
    }

    /** @brief The piece with this index, or silence if there is none (before the start). */
    const Piece &at(const std::vector<Piece> &pieces, long index) const {
        if (index < 0 || index >= static_cast<long>(pieces.size()))
            return m_zero;
        return pieces[static_cast<size_t>(index)];
    }

    /** @brief Circular convolution of length fftSize (what a product of spectra does). */
    Piece circular(const Piece &a, const Piece &b) const {
        Piece result = m_zero;
        for (size_t i = 0; i < m_fftSize; ++i) {
            if (a[i] == 0.0)
                continue;
            for (size_t j = 0; j < m_fftSize; ++j)
                result[(i + j) % m_fftSize] += a[i] * b[j];
        }
        return result;
    }

    /** @brief a + gain * b. */
    Piece sum(const Piece &a, const Piece &b, double gain) const {
        Piece result = a;
        for (size_t i = 0; i < m_fftSize; ++i)
            result[i] += gain * b[i];
        return result;
    }

    /** @brief Rolling window: sum over i of u[tu - i] * v[tv - P + 1 + i]. */
    Piece rolling(const std::vector<Piece> &u, long tu, const std::vector<Piece> &v,
                  long tv) const {
        Piece result = m_zero;
        for (long i = 0; i < m_partitions; ++i)
            result = sum(result, circular(at(u, tu - i), at(v, tv - m_partitions + 1 + i)), 1.0);
        return result;
    }

    /** @brief Fixed partitions: sum over i of u[tu - i] * partitions[i]. */
    Piece fixedKernel(const std::vector<Piece> &u, long tu,
                      const std::vector<Piece> &partitions) const {
        Piece result = m_zero;
        for (long i = 0; i < m_partitions; ++i)
            result = sum(result, circular(at(u, tu - i), partitions[static_cast<size_t>(i)]), 1.0);
        return result;
    }

    /** @brief Overlap-add a piece at the start of block t. */
    void place(size_t output, const Piece &piece, long t) {
        std::vector<double> &audio = m_audio[output];
        const size_t start = static_cast<size_t>(t) * m_blockSize;
        if (audio.size() < start + m_fftSize)
            audio.resize(start + m_fftSize, 0.0);
        for (size_t i = 0; i < m_fftSize; ++i)
            audio[start + i] += piece[i];
    }

    size_t m_blockSize;
    size_t m_fftSize;
    long m_partitions;
    bool m_stream;
    Piece m_zero;

    std::vector<Piece> m_x, m_a1, m_a2, m_w, m_d, m_b1, m_q;
    std::vector<Piece> m_kernel;
    std::vector<Piece> m_kernelWindow;
    long m_bTime = 0;
    float m_lastG5 = 0.0f;
    bool m_lastG5Valid = false;
    std::array<std::vector<double>, kOutputs> m_audio;
};

/** @brief A configuration to compare with the oracle. */
struct Scenario {
    size_t blockSize;
    size_t fftMultiplier;
    bool stream;
    size_t kernelSize; // File mode: kernel length in samples.
    size_t window;     // Stream mode: window length in blocks.
    size_t numBlocks;
    std::vector<Gains> gains;
};

/** @brief Run a scenario through the engine and the oracle; return the largest relative error. */
double scenarioError(const Scenario &scenario) {
    const size_t B = scenario.blockSize;
    const size_t numSamples = scenario.numBlocks * B;
    const std::vector<float> input = gyrus_test::makeNoise(numSamples, 4242);
    std::vector<float> kernel;
    std::vector<float> kernelInput;

    Engine engine;
    size_t partitions = 0;
    if (scenario.stream) {
        kernelInput = gyrus_test::makeNoise(numSamples, 777);
        engine.initializeStream(B, scenario.fftMultiplier, scenario.window);
        partitions = scenario.window;
    } else {
        kernel = gyrus_test::makeNoise(scenario.kernelSize, 1357);
        engine.initializeFile(kernel.data(), kernel.size(), B, scenario.fftMultiplier);
        partitions = engine.getNumPartitions();
    }

    const Outputs actual = runEngine(engine, input, kernelInput, scenario.gains);

    NetworkOracle oracle(B, engine.getFftSize(), partitions, scenario.stream, kernel);
    for (size_t t = 0; t < scenario.numBlocks; ++t) {
        oracle.processBlock(input, kernelInput, t * B,
                            scenario.gains[std::min(t, scenario.gains.size() - 1)]);
    }

    double worst = 0.0;
    for (size_t k = 0; k < kOutputs; ++k) {
        worst = std::max(worst, gyrus_test::relativeError(actual[k], oracle.audio(k, numSamples)));
    }
    REQUIRE(engine.getRunawayResets() == 0);
    return worst;
}

/** @brief Convolution of a double signal with a kernel, truncated to the signal length. */
std::vector<double> convolveDouble(const std::vector<double> &signal,
                                   const std::vector<float> &kernel) {
    std::vector<double> result(signal.size(), 0.0);
    for (size_t n = 0; n < signal.size(); ++n) {
        const size_t taps = std::min(kernel.size(), n + 1);
        for (size_t k = 0; k < taps; ++k)
            result[n] += static_cast<double>(kernel[k]) * signal[n - k];
    }
    return result;
}

/** @brief The signal delayed by `delay` samples (same length, zeros come in at the start). */
std::vector<double> delayed(const std::vector<double> &signal, size_t delay) {
    std::vector<double> result(signal.size(), 0.0);
    for (size_t n = delay; n < signal.size(); ++n)
        result[n] = signal[n - delay];
    return result;
}

/** @brief Noise followed by silence long enough to flush the tails of a kernel used twice. */
std::vector<float> noiseThenSilence(size_t blockSize, size_t kernelSize, size_t noiseBlocks) {
    const size_t flushBlocks = 2 * ((kernelSize + blockSize - 1) / blockSize) + 3;
    std::vector<float> signal((noiseBlocks + flushBlocks) * blockSize, 0.0f);
    const std::vector<float> noise = gyrus_test::makeNoise(noiseBlocks * blockSize, 99);
    std::copy(noise.begin(), noise.end(), signal.begin());
    return signal;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Ordinary convolution: results that follow from the definition of convolution, with no model of
// the network in the test.
// ---------------------------------------------------------------------------------------------

TEST_CASE("The FFT size is a power of two that holds the multiplier", "[network][fft]") {
    CHECK(Engine::fftSizeFor(512, 8) == 4096);
    CHECK(Engine::fftSizeFor(512, 2) == 1024);
    CHECK(Engine::fftSizeFor(64, 8) == 512);
    CHECK(Engine::fftSizeFor(100, 2) == 256); // Rounded up to a power of two.
    CHECK(Engine::fftSizeFor(1, 2) == 4);     // Never below 4.
    CHECK(Engine::fftSizeFor(3, 8) == 32);
}

TEST_CASE("With all coefficients at zero WET is the convolution of IN with the file kernel",
          "[network][accuracy]") {
    struct Case {
        size_t blockSize;
        size_t kernelSize;
        size_t fftMultiplier;
    };
    // Sizes that are shorter than, equal to, and not a multiple of the block size; a block size
    // that is not a power of two; the smallest FFT, which is enough for WET itself.
    const Case cases[] = {{16, 1, 2}, {16, 16, 2}, {16, 17, 2}, {16, 56, 8}, {64, 200, 2},
                          {5, 23, 4}, {1, 9, 2},   {8, 64, 16}, {32, 100, 8}};
    for (const Case &c : cases) {
        CAPTURE(c.blockSize, c.kernelSize, c.fftMultiplier);
        const std::vector<float> kernel = gyrus_test::makeNoise(c.kernelSize, 31);
        const std::vector<float> signal = noiseThenSilence(c.blockSize, c.kernelSize, 7);

        Engine engine;
        engine.initializeFile(kernel.data(), kernel.size(), c.blockSize, c.fftMultiplier);
        const Outputs outputs = runEngine(engine, signal, {}, {Gains{}});

        CHECK(gyrus_test::relativeError(
                  outputs[kWet], gyrus_test::directConvolution(signal, kernel)) < kTolerance);
        CHECK(engine.getRunawayResets() == 0);
    }
}

TEST_CASE("The first output block already holds the start of the response (no latency)",
          "[network][accuracy]") {
    const size_t blockSize = 32;
    const std::vector<float> kernel = gyrus_test::makeNoise(100, 5);
    std::vector<float> signal(8 * blockSize, 0.0f);
    signal[0] = 1.0f; // An impulse at the very first sample.

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs outputs = runEngine(engine, signal, {}, {Gains{}});

    for (size_t n = 0; n < kernel.size(); ++n) {
        CAPTURE(n);
        CHECK(std::fabs(outputs[kWet][n] - kernel[n]) < 1e-5f);
    }
}

TEST_CASE("CONV4 is the kernel applied to WET one block later, CONV5 the kernel with itself",
          "[network][accuracy]") {
    const size_t blockSize = 16;
    const size_t fftMultiplier = 8;
    const std::vector<float> kernel = gyrus_test::makeNoise(40, 8);
    const std::vector<float> signal = noiseThenSilence(blockSize, kernel.size(), 6);
    const std::vector<double> signalDouble(signal.begin(), signal.end());

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, fftMultiplier);
    const Outputs outputs = runEngine(engine, signal, {}, {Gains{}});

    // CONV4(KERNEL, WET): WET = IN * kernel; the loop gives CONV4 the previous block of WET.
    const std::vector<double> wet = convolveDouble(signalDouble, kernel);
    const std::vector<double> expected4 = delayed(convolveDouble(wet, kernel), blockSize);
    CHECK(gyrus_test::relativeError(outputs[kConv4], expected4) < kTolerance);

    // With g5 = 0, B1 is the kernel played once; CONV5(KERNEL, B1) is the kernel convolved with
    // itself, delayed by one block.
    std::vector<double> kernelAsSignal(signal.size(), 0.0);
    std::copy(kernel.begin(), kernel.end(), kernelAsSignal.begin());
    const std::vector<double> expected5 =
        delayed(convolveDouble(kernelAsSignal, kernel), blockSize);
    CHECK(gyrus_test::relativeError(outputs[kConv5], expected5) < kTolerance);
}

TEST_CASE("A loop returns after one block, with its coefficient", "[network][accuracy]") {
    // IN is an impulse and the window is 4 blocks. CONV1 convolves IN with A1 as seen one block
    // late; with the rolling window (sum of u[t - i] * a1[t - 4 + i]) the impulse meets A1 = IN
    // in block 2, and the loop output g1 * CONV1 meets it again in block 3.
    const size_t blockSize = 8;
    const float g1 = 0.25f;
    const std::vector<float> kernel(4 * blockSize, 0.0f);
    std::vector<float> signal(10 * blockSize, 0.0f);
    signal[0] = 1.0f;

    Engine engine;
    std::vector<float> kernelWithImpulse = kernel;
    kernelWithImpulse[0] = 1.0f;
    engine.initializeFile(kernelWithImpulse.data(), kernelWithImpulse.size(), blockSize, 8);
    REQUIRE(engine.getNumPartitions() == 4);

    Gains gains;
    gains.g1 = g1;
    const Outputs outputs = runEngine(engine, signal, {}, {gains});

    for (size_t n = 0; n < signal.size(); ++n) {
        float expected = 0.0f;
        if (n == 2 * blockSize)
            expected = 1.0f;
        if (n == 3 * blockSize)
            expected = g1;
        CAPTURE(n);
        CHECK(std::fabs(outputs[kConv1][n] - expected) < 1e-6f);
    }
}

TEST_CASE("The loop of B1 builds the kernel one block at a time", "[network][accuracy]") {
    // The kernel is an impulse at sample 0 of a 6-block file. B1 = KERNEL + g5 * CONV5(KERNEL, B1)
    // with one block of loop delay gives B1 = sum over t of g5^t * (impulse at block t). CONV3
    // uses the first 6 pieces of B1 as its kernel, so WET for an impulse input is g5^t at block t.
    // CONV5 itself is g5^(t-1) at block t, for t >= 1, and keeps going after the window.
    const size_t blockSize = 8;
    const size_t numPartitions = 6;
    const float g5 = 0.5f;
    std::vector<float> kernel(numPartitions * blockSize, 0.0f);
    kernel[0] = 1.0f;
    std::vector<float> signal(12 * blockSize, 0.0f);
    signal[0] = 1.0f;

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    REQUIRE(engine.getNumPartitions() == numPartitions);

    Gains gains;
    gains.g5 = g5;
    const Outputs outputs = runEngine(engine, signal, {}, {gains});

    for (size_t n = 0; n < signal.size(); ++n) {
        const size_t t = n / blockSize;
        const bool onBlockStart = n % blockSize == 0;
        const float expectedWet =
            onBlockStart && t < numPartitions ? std::pow(g5, static_cast<float>(t)) : 0.0f;
        const float expected5 =
            onBlockStart && t >= 1 ? std::pow(g5, static_cast<float>(t - 1)) : 0.0f;
        CAPTURE(n);
        CHECK(std::fabs(outputs[kWet][n] - expectedWet) < 1e-6f);
        CHECK(std::fabs(outputs[kConv5][n] - expected5) < 1e-6f);
    }
}

TEST_CASE("Stream mode with a one-block window multiplies the spectra of the current blocks",
          "[network][accuracy]") {
    const size_t blockSize = 16;
    const size_t numBlocks = 10;
    const std::vector<float> input = gyrus_test::makeNoise(numBlocks * blockSize, 11);
    const std::vector<float> kernelInput = gyrus_test::makeNoise(numBlocks * blockSize, 12);

    Engine engine;
    engine.initializeStream(blockSize, 4, 1);
    const Outputs outputs = runEngine(engine, input, kernelInput, {Gains{}});

    // WET = overlap-add, over the blocks t, of (block t of IN) * (block t of KERNEL).
    std::vector<double> expected((numBlocks + 2) * blockSize, 0.0);
    for (size_t t = 0; t < numBlocks; ++t) {
        for (size_t i = 0; i < blockSize; ++i) {
            for (size_t j = 0; j < blockSize; ++j) {
                expected[t * blockSize + i + j] +=
                    static_cast<double>(input[t * blockSize + i]) *
                    static_cast<double>(kernelInput[t * blockSize + j]);
            }
        }
    }
    expected.resize(numBlocks * blockSize);
    CHECK(gyrus_test::relativeError(outputs[kWet], expected) < kTolerance);
}

TEST_CASE("Stream mode convolves the last blocks of IN with the last blocks of KERNEL",
          "[network][accuracy]") {
    // IN is an impulse at sample 0. Block t of WET is then the block 2t - P + 1 of KERNEL (the
    // kernel window of block t starts at block t - P + 1 and the impulse sits at its i = t).
    const size_t blockSize = 8;
    const size_t numBlocks = 12;
    for (size_t window : {size_t{1}, size_t{2}, size_t{3}, size_t{4}, size_t{5}}) {
        CAPTURE(window);
        std::vector<float> input(numBlocks * blockSize, 0.0f);
        input[0] = 1.0f;
        const std::vector<float> kernelInput = gyrus_test::makeNoise(numBlocks * blockSize, 21);

        Engine engine;
        engine.initializeStream(blockSize, 4, window);
        const Outputs outputs = runEngine(engine, input, kernelInput, {Gains{}});

        for (size_t t = 0; t < numBlocks; ++t) {
            const long source = 2 * static_cast<long>(t) - static_cast<long>(window) + 1;
            const bool active = t < window && source >= 0;
            for (size_t r = 0; r < blockSize; ++r) {
                const float expected =
                    active ? kernelInput[static_cast<size_t>(source) * blockSize + r] : 0.0f;
                CAPTURE(t, r);
                CHECK(std::fabs(outputs[kWet][t * blockSize + r] - expected) < 1e-5f);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The whole network against the direct time-domain computation.
// ---------------------------------------------------------------------------------------------

TEST_CASE("File mode matches the direct computation of the whole network", "[network][oracle]") {
    Gains steady;
    steady.g1 = 0.02f;
    steady.g2 = 0.003f;
    steady.g4 = 0.003f;
    steady.g5 = 0.02f;

    Gains other;
    other.g1 = -0.015f;
    other.g2 = 0.004f;
    other.g4 = -0.002f;
    other.g5 = 0.03f;

    SECTION("block 8, kernel of 5 blocks") {
        CHECK(scenarioError({8, 16, false, 37, 0, 14, {steady}}) < kTolerance);
    }
    SECTION("block 16, kernel of 3 blocks, coefficients that change") {
        // g5 changes at block 5 and again at block 9, which starts B1 over each time.
        std::vector<Gains> gains(16, steady);
        for (size_t t = 5; t < 9; ++t)
            gains[t] = other;
        CHECK(scenarioError({16, 16, false, 41, 0, 16, gains}) < kTolerance);
    }
    SECTION("block 5, which is not a power of two") {
        CHECK(scenarioError({5, 32, false, 26, 0, 20, {steady}}) < kTolerance);
    }
    SECTION("block 1") {
        CHECK(scenarioError({1, 64, false, 9, 0, 24, {steady}}) < kTolerance);
    }
    SECTION("a one-block kernel") {
        CHECK(scenarioError({8, 16, false, 6, 0, 12, {steady}}) < kTolerance);
    }
    SECTION("only g4 and g2") {
        Gains onlyWet;
        onlyWet.g2 = 0.004f;
        onlyWet.g4 = 0.004f;
        CHECK(scenarioError({8, 16, false, 30, 0, 14, {onlyWet}}) < kTolerance);
    }
    SECTION("g4 goes back to zero") {
        // The ring that holds g4 * CONV4 skips zero pieces; it must forget the old pieces.
        std::vector<Gains> gains(16, steady);
        for (size_t t = 7; t < gains.size(); ++t)
            gains[t].g4 = 0.0f;
        CHECK(scenarioError({8, 16, false, 37, 0, 16, gains}) < kTolerance);
    }
    SECTION("g5 goes back to zero") {
        std::vector<Gains> gains(16, steady);
        for (size_t t = 7; t < gains.size(); ++t)
            gains[t].g5 = 0.0f;
        CHECK(scenarioError({8, 16, false, 37, 0, 16, gains}) < kTolerance);
    }
    SECTION("g5 changes while the kernel is still being played") {
        // Kernel of 5 blocks; g5 changes at blocks 2 and 3, so B1 starts again twice before the
        // first 5 pieces were recorded, and the recorded pieces are replaced one by one.
        std::vector<Gains> gains(18, steady);
        gains[2].g5 = 0.03f;
        gains[3].g5 = 0.01f;
        for (size_t t = 4; t < gains.size(); ++t)
            gains[t].g5 = 0.01f;
        CHECK(scenarioError({8, 16, false, 37, 0, 18, gains}) < kTolerance);
    }
}

TEST_CASE("Stream mode matches the direct computation of the whole network", "[network][oracle]") {
    Gains steady;
    steady.g1 = 0.02f;
    steady.g2 = 0.003f;
    steady.g4 = 0.003f;
    steady.g5 = 0.02f;

    Gains other;
    other.g1 = -0.015f;
    other.g2 = 0.0f;
    other.g4 = 0.002f;
    other.g5 = -0.02f;

    SECTION("window of 5 blocks") {
        CHECK(scenarioError({8, 16, true, 0, 5, 14, {steady}}) < kTolerance);
    }
    SECTION("window of 3 blocks, coefficients that change") {
        std::vector<Gains> gains(16, steady);
        for (size_t t = 6; t < 11; ++t)
            gains[t] = other;
        CHECK(scenarioError({16, 16, true, 0, 3, 16, gains}) < kTolerance);
    }
    SECTION("window of 1 block") {
        CHECK(scenarioError({8, 16, true, 0, 1, 12, {steady}}) < kTolerance);
    }
    SECTION("window longer than the signal") {
        CHECK(scenarioError({8, 16, true, 0, 20, 10, {steady}}) < kTolerance);
    }
    SECTION("block 5, which is not a power of two") {
        CHECK(scenarioError({5, 32, true, 0, 4, 18, {steady}}) < kTolerance);
    }
    SECTION("block 1") {
        CHECK(scenarioError({1, 64, true, 0, 6, 24, {steady}}) < kTolerance);
    }
}

TEST_CASE("The oracle agrees with the engine even when the result wraps around the FFT",
          "[network][oracle]") {
    // Large coefficients and the smallest FFT make the loops wrap around. A product of spectra
    // is a circular convolution and the oracle models exactly that, so they must still agree.
    Gains strong;
    strong.g1 = 0.03f;
    strong.g2 = 0.004f;
    strong.g4 = 0.004f;
    strong.g5 = 0.03f;
    CHECK(scenarioError({8, 4, true, 0, 4, 12, {strong}}) < 1e-4);
    CHECK(scenarioError({8, 4, false, 30, 0, 12, {strong}}) < 1e-4);
}

// ---------------------------------------------------------------------------------------------
// Contract and safety.
// ---------------------------------------------------------------------------------------------

TEST_CASE("The network engine reports its configuration", "[network][contract]") {
    Engine engine;
    CHECK_FALSE(engine.isInitialized());
    CHECK(engine.getBlockSize() == 0);
    CHECK(engine.getFftSize() == 0);
    CHECK(engine.getNumPartitions() == 0);
    CHECK(engine.getKernelSize() == 0);

    const std::vector<float> kernel(100, 0.5f);
    engine.initializeFile(kernel.data(), kernel.size(), 32, 8);
    CHECK(engine.isInitialized());
    CHECK(engine.getMode() == Engine::KernelMode::File);
    CHECK(engine.getBlockSize() == 32);
    CHECK(engine.getFftSize() == 256);
    CHECK(engine.getNumPartitions() == 4);
    CHECK(engine.getKernelSize() == 100);

    engine.initializeStream(64, 4, 7);
    CHECK(engine.getMode() == Engine::KernelMode::Stream);
    CHECK(engine.getBlockSize() == 64);
    CHECK(engine.getFftSize() == 256);
    CHECK(engine.getNumPartitions() == 7);
    CHECK(engine.getKernelSize() == 0);
}

TEST_CASE("The network engine rejects use before initialization", "[network][contract]") {
    Engine engine;
    std::vector<float> block(16, 0.0f);
    std::array<std::vector<float>, kOutputs> out;
    float *pointers[kOutputs];
    for (size_t k = 0; k < kOutputs; ++k) {
        out[k].assign(16, 0.0f);
        pointers[k] = out[k].data();
    }
    CHECK_THROWS_AS(engine.process(block.data(), block.data(), pointers, 16), std::logic_error);
    CHECK_NOTHROW(engine.reset());
    CHECK_NOTHROW(engine.setCoefficients(0.1f, 0.2f, 0.3f, 0.4f));
}

TEST_CASE("The network engine rejects invalid arguments", "[network][contract]") {
    Engine engine;
    const std::vector<float> kernel(10, 1.0f);

    CHECK_THROWS_AS(engine.initializeFile(nullptr, 10, 16, 8), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), 0, 16, 8), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), 10, 0, 8), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), 10, 16, 1), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), 10, 16, 65), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), 10, Engine::kMaxBlockSize + 1, 8),
                    std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeStream(0, 8, 4), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeStream(16, 1, 4), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeStream(16, 8, 0), std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeStream(16, 8, Engine::kMaxPartitions + 1),
                    std::invalid_argument);
    CHECK_THROWS_AS(Engine::fftSizeFor(0, 8), std::invalid_argument);
    CHECK_THROWS_AS(Engine::fftSizeFor(16, 0), std::invalid_argument);

    // A configuration that would need more than the memory limit is refused.
    CHECK_THROWS_AS(engine.initializeStream(65536, 64, 1000), std::invalid_argument);
    CHECK_FALSE(engine.isInitialized());

    engine.initializeStream(16, 8, 4);
    std::vector<float> block(16, 0.0f);
    std::array<std::vector<float>, kOutputs> out;
    float *pointers[kOutputs];
    for (size_t k = 0; k < kOutputs; ++k) {
        out[k].assign(16, 0.0f);
        pointers[k] = out[k].data();
    }
    CHECK_NOTHROW(engine.process(block.data(), block.data(), pointers, 16));
    CHECK_THROWS_AS(engine.process(block.data(), block.data(), pointers, 15),
                    std::invalid_argument);
    CHECK_THROWS_AS(engine.process(nullptr, block.data(), pointers, 16), std::invalid_argument);
    CHECK_THROWS_AS(engine.process(block.data(), nullptr, pointers, 16), std::invalid_argument);
    CHECK_THROWS_AS(engine.process(block.data(), block.data(), nullptr, 16), std::invalid_argument);
    float *withNull[kOutputs] = {pointers[0], pointers[1], nullptr, pointers[3], pointers[4]};
    CHECK_THROWS_AS(engine.process(block.data(), block.data(), withNull, 16),
                    std::invalid_argument);

    // File mode does not need the kernel input.
    engine.initializeFile(kernel.data(), kernel.size(), 16, 8);
    CHECK_NOTHROW(engine.process(block.data(), nullptr, pointers, 16));
}

TEST_CASE("A failed initialize leaves the network engine unchanged", "[network][contract]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(48, 3);
    const std::vector<float> signal = gyrus_test::makeNoise(8 * blockSize, 4);

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs expected = runEngine(engine, signal, {}, {Gains{}});

    engine.reset();
    CHECK_THROWS_AS(engine.initializeFile(kernel.data(), kernel.size(), blockSize, 1),
                    std::invalid_argument);
    CHECK_THROWS_AS(engine.initializeStream(65536, 64, 1000), std::invalid_argument);
    REQUIRE(engine.isInitialized());
    CHECK(engine.getMode() == Engine::KernelMode::File);
    CHECK(engine.getBlockSize() == blockSize);

    const Outputs again = runEngine(engine, signal, {}, {Gains{}});
    for (size_t k = 0; k < kOutputs; ++k)
        CHECK(again[k] == expected[k]);
}

TEST_CASE("reset() forgets the audio but keeps the kernel", "[network][contract]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(70, 6);
    const std::vector<float> signal = gyrus_test::makeNoise(9 * blockSize, 7);

    Gains gains;
    gains.g1 = 0.01f;
    gains.g2 = 0.002f;
    gains.g4 = 0.002f;
    gains.g5 = 0.01f;

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs first = runEngine(engine, signal, {}, {gains});
    engine.reset();
    const Outputs second = runEngine(engine, signal, {}, {gains});
    for (size_t k = 0; k < kOutputs; ++k)
        CHECK(second[k] == first[k]);

    // Stream mode as well.
    const std::vector<float> kernelInput = gyrus_test::makeNoise(9 * blockSize, 8);
    engine.initializeStream(blockSize, 8, 4);
    const Outputs streamFirst = runEngine(engine, signal, kernelInput, {gains});
    engine.reset();
    const Outputs streamSecond = runEngine(engine, signal, kernelInput, {gains});
    for (size_t k = 0; k < kOutputs; ++k)
        CHECK(streamSecond[k] == streamFirst[k]);
}

TEST_CASE("The network engine can work in place", "[network][contract]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(50, 9);
    const std::vector<float> signal = gyrus_test::makeNoise(8 * blockSize, 10);
    Gains gains;
    gains.g1 = 0.01f;
    gains.g5 = 0.01f;

    Engine reference;
    reference.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs expected = runEngine(reference, signal, {}, {gains});

    // Every output buffer in turn is the input buffer.
    for (size_t shared = 0; shared < kOutputs; ++shared) {
        CAPTURE(shared);
        Engine engine;
        engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
        engine.setCoefficients(gains.g1, gains.g2, gains.g4, gains.g5);

        Outputs outputs;
        for (std::vector<float> &output : outputs)
            output.assign(signal.size(), 0.0f);
        for (size_t t = 0; t < signal.size() / blockSize; ++t) {
            std::vector<float> inPlace(signal.begin() + static_cast<long>(t * blockSize),
                                       signal.begin() + static_cast<long>((t + 1) * blockSize));
            float *pointers[kOutputs];
            for (size_t k = 0; k < kOutputs; ++k)
                pointers[k] = k == shared ? inPlace.data() : outputs[k].data() + t * blockSize;
            engine.process(inPlace.data(), nullptr, pointers, blockSize);
            std::copy(inPlace.begin(), inPlace.end(),
                      outputs[shared].begin() + static_cast<long>(t * blockSize));
        }
        for (size_t k = 0; k < kOutputs; ++k)
            CHECK(outputs[k] == expected[k]);
    }
}

TEST_CASE("Silence in gives silence out", "[network][contract]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(50, 9);
    const std::vector<float> silence(6 * blockSize, 0.0f);
    Gains gains;
    gains.g1 = 0.01f;
    gains.g2 = 0.01f;
    gains.g4 = 0.01f;
    gains.g5 = 0.01f;

    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs outputs = runEngine(engine, silence, {}, {gains});

    // CONV5 and CONV4 may ring from the kernel itself (B1 is the kernel played once); the ones
    // that depend on IN must be silent.
    for (size_t k : {kConv1, kConv2, kWet, kConv4}) {
        CAPTURE(k);
        for (float sample : outputs[k])
            CHECK(sample == 0.0f);
    }
}

TEST_CASE("A block with NaN clears the state and outputs silence", "[network][safety]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(50, 9);
    std::vector<float> signal = gyrus_test::makeNoise(6 * blockSize, 10);

    Engine fresh;
    fresh.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const std::vector<float> clean(signal.begin() + 3 * static_cast<long>(blockSize), signal.end());
    const Outputs expected = runEngine(fresh, clean, {}, {Gains{}});

    // The same blocks after a block with NaN in the middle of the stream.
    signal[2 * blockSize + 3] = std::numeric_limits<float>::quiet_NaN();
    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs outputs = runEngine(engine, signal, {}, {Gains{}});

    CHECK(engine.getRunawayResets() == 1);
    for (size_t k = 0; k < kOutputs; ++k) {
        for (size_t i = 2 * blockSize; i < 3 * blockSize; ++i) {
            CAPTURE(k, i);
            CHECK(outputs[k][i] == 0.0f);
        }
    }
    // After the reset the engine behaves like a new one.
    for (size_t k = 0; k < kOutputs; ++k) {
        for (size_t i = 0; i < clean.size(); ++i) {
            CAPTURE(k, i);
            CHECK(outputs[k][3 * blockSize + i] == expected[k][i]);
        }
    }
}

TEST_CASE("A loop with too much gain is stopped instead of growing without bound",
          "[network][safety]") {
    const size_t blockSize = 16;
    const size_t numBlocks = 200;
    const std::vector<float> input = gyrus_test::makeNoise(numBlocks * blockSize, 1);
    const std::vector<float> kernelInput = gyrus_test::makeNoise(numBlocks * blockSize, 2);

    Gains reckless;
    reckless.g1 = 1.0f;
    reckless.g2 = 1.0f;
    reckless.g4 = 1.0f;
    reckless.g5 = 1.0f;

    Engine engine;
    engine.initializeStream(blockSize, 8, 8);
    const Outputs outputs = runEngine(engine, input, kernelInput, {reckless});

    CHECK(engine.getRunawayResets() >= 1);
    for (size_t k = 0; k < kOutputs; ++k) {
        for (float sample : outputs[k]) {
            REQUIRE(std::isfinite(sample));
            REQUIRE(std::fabs(sample) <= Engine::kRunawayLimit);
        }
    }
}

TEST_CASE("Coefficients that are not finite count as zero", "[network][safety]") {
    const size_t blockSize = 16;
    const std::vector<float> kernel = gyrus_test::makeNoise(50, 9);
    const std::vector<float> signal = gyrus_test::makeNoise(8 * blockSize, 10);

    Engine reference;
    reference.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs expected = runEngine(reference, signal, {}, {Gains{}});

    Gains bad;
    bad.g1 = std::numeric_limits<float>::quiet_NaN();
    bad.g2 = std::numeric_limits<float>::infinity();
    bad.g4 = -std::numeric_limits<float>::infinity();
    bad.g5 = std::numeric_limits<float>::quiet_NaN();
    Engine engine;
    engine.initializeFile(kernel.data(), kernel.size(), blockSize, 8);
    const Outputs outputs = runEngine(engine, signal, {}, {bad});

    CHECK(engine.getRunawayResets() == 0);
    for (size_t k = 0; k < kOutputs; ++k)
        CHECK(outputs[k] == expected[k]);
}
