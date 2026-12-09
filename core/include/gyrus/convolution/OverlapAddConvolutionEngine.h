#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

#include "gyrus/convolution/ConvolutionEngine.h"
#include "gyrus/fft/KissFFTWrapper.h"

namespace gyrus {

/**
 * @brief Uniformly partitioned FFT convolution with a frequency-domain delay line.
 *
 * The kernel is cut into partitions that are each one audio block long, and the spectrum of
 * every partition is computed once, in initialize(). For each incoming block, process():
 *   1. transforms the block (zero-padded to the FFT size) and stores its spectrum in a ring
 *      buffer that holds the spectra of the last P blocks (the frequency-domain delay line),
 *   2. multiplies the stored spectrum of block n-p with the spectrum of kernel partition p and
 *      sums these products over all P partitions, still in the frequency domain,
 *   3. transforms the sum back with one inverse FFT,
 *   4. adds the tail saved from the previous block to the first block of samples (overlap-add)
 *      and saves the new tail for the next call.
 *
 * Per block this costs one forward FFT, one inverse FFT and P multiply-accumulate passes over
 * the spectrum, instead of 2 * P FFTs. The output is the exact causal convolution of the input
 * stream with the kernel, so the engine adds no latency of its own.
 *
 * process() never allocates memory and takes no locks, so it can run on an audio thread. Any
 * block size >= 1 is supported (it does not have to be a power of two), but it is fixed by
 * initialize(): call initialize() again to change it.
 */
class OverlapAddConvolutionEngine : public ConvolutionEngine {
  public:
    OverlapAddConvolutionEngine() = default;
    ~OverlapAddConvolutionEngine() override = default;

    /**
     * @brief Split the kernel into partitions, transform them and allocate every buffer that
     *        process() needs.
     *
     * Strong exception guarantee: if this throws, the engine keeps its previous state.
     * @param kernel Pointer to kernel samples (copied, so it may be freed afterwards).
     * @param kernelSize Number of samples in the kernel.
     * @param blockSize Number of samples per process() call (any value >= 1).
     * @throws std::invalid_argument if kernel is null or a size is zero.
     * @throws std::runtime_error if the partition plan is not a uniform one-block plan.
     */
    void initialize(const float *kernel, size_t kernelSize, size_t blockSize) override;

    /**
     * @brief Convolve one block of the input stream with the kernel.
     *
     * Real-time safe: no allocation, no locks. input and output may be the same buffer.
     * @param input numSamples input samples.
     * @param output Receives numSamples output samples.
     * @param numSamples Must equal the block size passed to initialize().
     * @throws std::logic_error if the engine is not initialized.
     * @throws std::invalid_argument if numSamples differs from the block size or a pointer is
     *         null.
     */
    void process(const float *input, float *output, size_t numSamples) override;

    /**
     * @brief Forget all audio history (input blocks and pending tail) but keep the kernel.
     *
     * Not real-time safe in the strict sense (it clears every spectrum), but it never allocates.
     */
    void reset() override;

    /** @brief Kernel length given to initialize(), or 0 if not initialized. */
    size_t getKernelSize() const override { return m_kernelSize; }

    /** @brief Block size given to initialize(), or 0 if not initialized. */
    size_t getBlockSize() const override { return m_blockSize; }

  private:
    /** One half-spectrum of a real FFT (fftSize / 2 + 1 complex bins). */
    using Spectrum = std::vector<std::complex<float>>;

    size_t m_kernelSize = 0;
    size_t m_blockSize = 0;
    size_t m_fftSize = 0;
    size_t m_numPartitions = 0;
    bool m_initialized = false;

    std::unique_ptr<KissFFTWrapper> m_fft;

    /** Spectrum of each kernel partition; computed once in initialize(). */
    std::vector<Spectrum> m_kernelSpectra;

    /**
     * Frequency-domain delay line: a ring buffer with one spectrum per partition. The slot at
     * m_newestSlot holds the current block; walking forward (with wrap-around) from it reaches
     * progressively older blocks.
     */
    std::vector<Spectrum> m_inputSpectra;
    size_t m_newestSlot = 0;

    /** Sum over all partitions of (input spectrum * kernel spectrum) for the current block. */
    Spectrum m_accumSpectrum;

    /** fftSize samples: first holds the zero-padded input block, then the inverse FFT result. */
    std::vector<float> m_timeBuffer;

    /** The blockSize samples of the previous result that spill over into the next block. */
    std::vector<float> m_overlap;
};

} // namespace gyrus
