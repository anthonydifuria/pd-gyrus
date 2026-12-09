#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

#include "gyrus/fft/KissFFTWrapper.h"

namespace gyrus {

/**
 * @brief Uniformly partitioned FFT convolution whose kernel is a live audio stream.
 *
 * OverlapAddConvolutionEngine convolves a stream with a kernel that is known in full before the
 * processing starts. Here the kernel arrives as a second stream, block by block, and it is always
 * the last windowBlocks blocks of that stream (a rolling window). Both streams are cut into blocks
 * of blockSize samples, and every block is transformed once, with one forward FFT. Calling P the
 * number of blocks of the window and t the current block, the engine keeps the spectra of the last
 * P blocks of each stream, and for every block it
 *   1. transforms the new input block and the new kernel block (both zero-padded to the FFT size)
 *      and stores their spectra in two ring buffers,
 *   2. sums, still in the frequency domain, the products
 *
 *          input spectrum of block t - i  *  kernel spectrum of block t - P + 1 + i
 *
 *      for i = 0 ... P - 1, which is the partitioned convolution of the input with a kernel made
 *      of the last P kernel blocks, oldest first (partition i of the kernel is the kernel block
 *      t - P + 1 + i),
 *   3. transforms the sum back with one inverse FFT, and adds the tail kept from the previous block
 *      to the first block of samples (overlap-add).
 *
 * Per block this costs three FFTs and P multiply-accumulate passes over the spectrum. There is no
 * added latency: a kernel block takes part in the output from the very block in which it arrives
 * (as the last part of the kernel, so it acts on the input of P - 1 blocks earlier).
 *
 * The kernel changes at every block, and the output block t uses the kernel as it is at block t.
 * The tail of a block (the part of the result that falls in the following block) is the one
 * computed with the kernel of its own block and is not recomputed when the kernel changes. A
 * kernel that does not change inside the window gives the same result as a fixed kernel.
 *
 * Until the window has been filled (the first P - 1 blocks) the kernel blocks that have not
 * arrived yet are silent, so the output starts quiet and grows to its full strength.
 *
 * Level: the convolution of two audio signals adds up to windowBlocks * blockSize products per
 * output sample, so its output is much louder than a convolution with a normalized kernel.
 *
 * process() never allocates memory and takes no locks, so it can run on an audio thread. Samples
 * that are not finite are replaced by 0 before they enter the engine. initialize() allocates, so
 * it must not be called from an audio thread.
 */
class LiveKernelConvolutionEngine {
  public:
    /** @brief Largest accepted block size (16M samples), the same limit as the other engines. */
    static constexpr size_t kMaxBlockSize = size_t{1} << 24;

    /** @brief Largest number of blocks in the window. */
    static constexpr size_t kMaxWindowBlocks = size_t{1} << 20;

    /** @brief Memory the buffers may take (1 GiB); a larger configuration is rejected. */
    static constexpr double kMaxMemoryBytes = 1024.0 * 1024.0 * 1024.0;

    LiveKernelConvolutionEngine() = default;
    ~LiveKernelConvolutionEngine() = default;

    /**
     * @brief Choose the block size and the length of the kernel window, and allocate every buffer
     *        that process() needs.
     *
     * It discards all audio history. Strong exception guarantee: if it throws, the engine keeps
     * its previous state.
     * @param blockSize Number of samples per process() call (1 to kMaxBlockSize; it does not have
     *        to be a power of two).
     * @param windowBlocks Length of the kernel window in blocks (1 to kMaxWindowBlocks): the
     *        kernel is the last windowBlocks * blockSize samples of the kernel stream.
     * @throws std::invalid_argument if an argument is out of range or the buffers would take more
     *         than kMaxMemoryBytes.
     */
    void initialize(size_t blockSize, size_t windowBlocks);

    /**
     * @brief Convolve one block of the input stream with the last window of the kernel stream.
     *
     * Real-time safe: no allocation, no locks. Both inputs are read before the output is written,
     * so the output may be the same buffer as either of them.
     * @param input numSamples samples of the stream to convolve.
     * @param kernelInput numSamples samples of the kernel stream.
     * @param output Receives numSamples output samples.
     * @param numSamples Must equal the block size passed to initialize().
     * @throws std::logic_error if the engine is not initialized.
     * @throws std::invalid_argument if numSamples differs from the block size or a pointer is
     *         null.
     */
    void process(const float *input, const float *kernelInput, float *output, size_t numSamples);

    /**
     * @brief Forget all audio history (both streams and the pending tail) but keep the settings.
     *
     * It clears every spectrum, so it takes time proportional to the window, but it never
     * allocates.
     */
    void reset();

    /** @brief Block size given to initialize(), or 0 if not initialized. */
    size_t getBlockSize() const { return m_blockSize; }

    /** @brief Number of blocks in the kernel window, or 0 if not initialized. */
    size_t getWindowBlocks() const { return m_windowBlocks; }

    /** @brief Length of the kernel window in samples (blocks times block size). */
    size_t getWindowSize() const { return m_windowBlocks * m_blockSize; }

    /** @brief Size of the FFT in use, or 0 if not initialized. */
    size_t getFftSize() const { return m_fftSize; }

  private:
    /** One half-spectrum of a real FFT (fftSize / 2 + 1 complex bins). */
    using Spectrum = std::vector<std::complex<float>>;

    size_t m_blockSize = 0;
    size_t m_windowBlocks = 0;
    size_t m_fftSize = 0;
    bool m_initialized = false;

    std::unique_ptr<KissFFTWrapper> m_fft;

    /**
     * Two ring buffers with one spectrum per block of the window, moved together: the slot at
     * m_newestSlot holds the current block of both streams, and walking forward (with wrap-around)
     * from it reaches progressively older blocks.
     */
    std::vector<Spectrum> m_inputSpectra;
    std::vector<Spectrum> m_kernelSpectra;
    size_t m_newestSlot = 0;

    /** Sum over the window of the products of the spectra, for the current block. */
    Spectrum m_accumSpectrum;

    /** fftSize samples: first the zero-padded input block, then the inverse FFT result. */
    std::vector<float> m_timeBuffer;

    /** fftSize samples: the zero-padded kernel block. */
    std::vector<float> m_kernelBuffer;

    /** The blockSize samples of the previous result that spill over into the next block. */
    std::vector<float> m_overlap;
};

} // namespace gyrus
