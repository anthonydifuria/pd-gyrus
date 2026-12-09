#pragma once

#include <cstddef>
#include <memory>

namespace gyrus {

/**
 * @brief A network of five convolutions with feedback, computed entirely in the frequency domain.
 *
 * The network (every name is an audio stream; g1, g2, g4 and g5 are numbers):
 *
 *     A1  = IN + g1 * CONV1(IN,     A1)          B1 = KERNEL + g5 * CONV5(KERNEL, B1)
 *     A2  = A1 + g2 * CONV2(IN,     WET)         B2 = B1     + g4 * CONV4(KERNEL, WET)
 *     WET = CONV3(A2, B2)                        DRY = IN
 *
 * process() returns the outputs of the five convolutions as five separate audio streams (CONV3
 * is WET), each before its coefficient. DRY is the input itself and is left to the caller. With
 * g1 = g2 = g4 = g5 = 0 the network reduces to WET = CONV(IN, KERNEL): an ordinary convolution.
 *
 * Frequency domain: IN (and KERNEL in stream mode) goes through one forward FFT per block, the
 * five outputs go through one inverse FFT each, and everything in between (the convolutions, the
 * sums, the coefficients and the loops) is products and sums of spectra.
 *
 * Pieces: block t of every signal is stored as a "piece", the N-point spectrum of a short
 * sequence that starts at sample t * B (B is the block size). The signal is the overlap-add of
 * its pieces. A piece of the input has B samples. A convolution makes longer pieces (lengths a
 * and b give a + b - 1), and that is how the tails travel: nothing is cut back to a block until
 * the inverse FFT of an output, where the first B samples are the output block and the rest is
 * added to the following blocks.
 *
 * Every convolution is the partitioned convolution of gyrus.conv~: a frequency-domain delay line
 * and P partitions, adding no latency. Its output piece for block t is
 *
 *     sum over i = 0 .. P-1 of   U[t - i] * K[i]
 *
 * where U are the pieces of its input (newest first) and K[i] is partition i of its kernel (i = 0
 * is the start of the kernel). When both operands are streams, the kernel is a rolling window:
 * the last P pieces of the stream, oldest first,
 *
 *     CONV(U, V)[t] = sum over i = 0 .. P-1 of   U[tu - i] * V[tv - P + 1 + i]
 *
 * (tu and tv are the newest pieces available of U and V). This is the convolution of the last P
 * blocks of one stream with the last P blocks of the other, and it is symmetric in U and V. With
 * P = 1 it is the product of the spectra of the two current blocks.
 *
 * Loops: A1, B1 and WET return into their own loop, or into CONV2 and CONV4, with a delay of one
 * block (B samples): block t uses the pieces up to block t - 1. A convolution needs its whole
 * input block, so no loop can be shorter than a block. Everything that does not go through a loop
 * (IN to WET) has no latency.
 *
 * Kernel modes:
 *  - File: the kernel is a fixed impulse response (initializeFile()) cut into P partitions, and
 *    the network starts at sample 0 of the stream. KERNEL is the file played once: block t of
 *    it is partition t, for t < P, then silence. CONV4 and CONV5 use the fixed partitions as
 *    their kernel. B1 is therefore a transient that starts at the reset, and CONV3 uses as
 *    its kernel its first P pieces, recorded while they are produced, plus the rolling window of
 *    g4 * CONV4. When g5 changes, B1 starts again from block 0 and the recorded pieces are
 *    replaced one by one, so the effect of g5 on WET takes P blocks to complete.
 *  - Stream: the kernel is a live signal: every CONV uses the rolling window of its second
 *    stream, so the kernel is always the last P blocks of KERNEL.
 *
 * The window length is P blocks: the kernel length in file mode, a parameter in stream mode. The
 * input of the loops and the other streams always use a window of P blocks too.
 *
 * FFT size: a product of spectra is a circular convolution, so a result that is longer than the
 * FFT wraps around onto its beginning (time aliasing). The pieces of a loop get longer by about
 * one block every time they go round it, so the FFT is a multiple of the block size (fftSizeFor())
 * and the loops are exact only for as many rounds as fit in it. The contribution of round k is
 * proportional to the k-th power of the loop gain, so with small coefficients the error stays
 * below the rounding noise. A convolution of two audio signals adds up to P * B products, so it
 * has a very large gain: g1 ... g5 must be small (usually below 0.01) or a loop grows without
 * bound.
 *
 * Safety: if any output is not finite or larger than kRunawayLimit, process() clears the whole
 * state, outputs silence for that block and counts the event (see getRunawayResets()).
 *
 * process() never allocates memory and takes no locks. Only initializeFile() and
 * initializeStream() allocate, so they must not be called from an audio thread. The engine does
 * not derive from ConvolutionEngine because it has several inputs and outputs.
 */
class NetworkConvolutionEngine {
  public:
    /** @brief Number of convolution outputs: CONV1, CONV2, CONV3 (= WET), CONV4 and CONV5. */
    static constexpr size_t kNumOutputs = 5;

    /** @brief Largest accepted block size (16M samples), the same limit as the other engines. */
    static constexpr size_t kMaxBlockSize = size_t{1} << 24;

    /** @brief Smallest and largest accepted ratio between the FFT size and the block size. */
    static constexpr size_t kMinFftMultiplier = 2;
    static constexpr size_t kMaxFftMultiplier = 64;

    /** @brief Largest FFT size accepted. */
    static constexpr size_t kMaxFftSize = size_t{1} << 26;

    /** @brief Largest number of partitions (window length in blocks). */
    static constexpr size_t kMaxPartitions = size_t{1} << 20;

    /** @brief Memory the buffers may take (1 GiB); a larger configuration is rejected. */
    static constexpr double kMaxMemoryBytes = 1024.0 * 1024.0 * 1024.0;

    /** @brief An output sample larger than this (or not finite) clears the state. */
    static constexpr float kRunawayLimit = 1.0e5f;

    /** @brief Where the kernel comes from. */
    enum class KernelMode {
        File,  // A fixed impulse response given to initializeFile().
        Stream // The live signal at the KERNEL input.
    };

    NetworkConvolutionEngine();
    ~NetworkConvolutionEngine();

    NetworkConvolutionEngine(const NetworkConvolutionEngine &) = delete;
    NetworkConvolutionEngine &operator=(const NetworkConvolutionEngine &) = delete;

    /**
     * @brief FFT size used for a block size: the smallest power of two that is >= blockSize *
     *        fftMultiplier, and at least 4.
     * @throws std::invalid_argument if an argument is out of range or the result would exceed
     *         kMaxFftSize.
     */
    static size_t fftSizeFor(size_t blockSize, size_t fftMultiplier);

    /**
     * @brief Set up the engine with a fixed kernel (file mode).
     *
     * The kernel is cut into partitions of one block and transformed once; its length (rounded
     * up to whole blocks) becomes the window length P. This is the only call, with
     * initializeStream(), that allocates. It discards all state. Strong exception guarantee: if
     * it throws, the engine keeps its previous state.
     * @param kernel Kernel samples (copied).
     * @param kernelSize Number of samples (> 0).
     * @param blockSize Samples per process() call (1 to kMaxBlockSize).
     * @param fftMultiplier FFT size / block size, rounded up to a power of two (2 to
     *        kMaxFftMultiplier). 8 is a good default.
     * @throws std::invalid_argument if an argument is invalid or the buffers would take more
     *         than kMaxMemoryBytes.
     */
    void initializeFile(const float *kernel, size_t kernelSize, size_t blockSize,
                        size_t fftMultiplier);

    /**
     * @brief Set up the engine for a live kernel (stream mode).
     * @param blockSize Samples per process() call (1 to kMaxBlockSize).
     * @param fftMultiplier FFT size / block size (see initializeFile()).
     * @param windowBlocks Window length P in blocks (1 to kMaxPartitions).
     * @throws std::invalid_argument as initializeFile().
     */
    void initializeStream(size_t blockSize, size_t fftMultiplier, size_t windowBlocks);

    /**
     * @brief Set the four coefficients. Real-time safe; they are read at the start of the next
     *        block. A value that is not finite counts as 0. All start at 0 (loops off).
     */
    void setCoefficients(float g1, float g2, float g4, float g5);

    /**
     * @brief Process one block.
     *
     * Real-time safe. All inputs are read before any output is written, so an output buffer may
     * be the same as an input buffer.
     * @param input numSamples samples of IN.
     * @param kernelInput numSamples samples of KERNEL. Required in stream mode, ignored in file
     *        mode (it may be null).
     * @param outputs kNumOutputs distinct buffers of numSamples samples each: CONV1, CONV2,
     *        CONV3 (= WET), CONV4, CONV5.
     * @param numSamples Must equal the block size.
     * @throws std::logic_error if the engine is not initialized.
     * @throws std::invalid_argument if numSamples differs from the block size or a required
     *         pointer is null.
     */
    void process(const float *input, const float *kernelInput, float *const *outputs,
                 size_t numSamples);

    /** @brief Forget all audio (history, tails and loops), keep the kernel. Never allocates. */
    void reset();

    /** @brief True after a successful initializeFile() or initializeStream(). */
    bool isInitialized() const { return m_impl != nullptr; }

    /** @brief Kernel mode of the current configuration (File if not initialized). */
    KernelMode getMode() const;

    /** @brief Block size, or 0 if not initialized. */
    size_t getBlockSize() const;

    /** @brief FFT size, or 0 if not initialized. */
    size_t getFftSize() const;

    /** @brief Window length P in blocks, or 0 if not initialized. */
    size_t getNumPartitions() const;

    /** @brief Number of kernel samples in file mode, 0 otherwise. */
    size_t getKernelSize() const;

    /** @brief How many times the state was cleared because an output ran away or was not finite. */
    size_t getRunawayResets() const { return m_runawayResets; }

  private:
    struct Impl;

    std::unique_ptr<Impl> m_impl;
    float m_g1 = 0.0f;
    float m_g2 = 0.0f;
    float m_g4 = 0.0f;
    float m_g5 = 0.0f;
    size_t m_runawayResets = 0;
};

} // namespace gyrus
