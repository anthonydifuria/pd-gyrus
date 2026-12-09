#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

#include "gyrus/fft/KissFFTWrapper.h"

namespace gyrus {

/**
 * @brief Several convolutions in series, computed inside one FFT with a single inverse FFT.
 *
 * Convolving a signal with kernel 1 and then with kernel 2 gives the same result as multiplying
 * the spectra X * H1 * H2. This engine does exactly that, for any number of kernels in series
 * (called stages). Per block it runs one forward FFT of the input, one multiply-accumulate pass
 * per partition of every stage, and one inverse FFT of the final sum. Nothing goes back to the
 * time domain between two stages.
 *
 * How the stages are chained: every kernel is cut into partitions that are one block long (the
 * same layout as UniformPartitioning), and every stage owns a frequency-domain delay line.
 *   - Stage 0 keeps the spectra of the last P0 input blocks and sums, over its partitions,
 *     (spectrum of block n-p) * (spectrum of partition p), as OverlapAddConvolutionEngine does.
 *   - That sum is the exact spectrum of the output frame of stage 0 (before overlap-add). It is
 *     stored in the delay line of stage 1, which repeats the same operation with its own
 *     partitions, and so on.
 *   - The sum of the last stage goes through one inverse FFT, and the overlap-add adds the tail
 *     saved from the previous blocks.
 *
 * FFT size: a product of spectra is a circular convolution, so it is only exact if the whole
 * result fits in the FFT. One block (B samples) convolved with a partition (B samples) gives
 * 2B - 1 samples, and every further stage adds B - 1 samples. With K stages the FFT must hold
 * (K + 1) * B - K samples, so requiredFftSize() returns the next power of two (at least 4).
 * For one stage this is the size OverlapAddConvolutionEngine uses; for two stages and B = 512 it
 * is 2048 instead of 1024. If the FFT were smaller, the end of the result would wrap around onto
 * its beginning.
 *
 * Cost: the longer FFT has more bins, so every multiply-accumulate pass costs more than in
 * OverlapAddConvolutionEngine. Chaining the stages here is not cheaper than running one engine
 * per stage in series; it removes the intermediate inverse and forward FFT, and it is exact. It
 * is meant for building and checking frequency-domain networks.
 *
 * Like OverlapAddConvolutionEngine, the engine adds no latency of its own (the first output
 * block already contains the first samples of the combined response), process() never allocates
 * memory and takes no locks, and any block size >= 1 is supported (fixed by initialize()). It
 * does not derive from ConvolutionEngine because that interface has a single kernel.
 */
class CascadeConvolutionEngine {
  public:
    /** @brief Most stages accepted (a guard against absurd configurations). */
    static constexpr size_t kMaxStages = 16;

    /** @brief Largest accepted block size (16M samples), the same limit as UniformPartitioning. */
    static constexpr size_t kMaxBlockSize = size_t{1} << 24;

    /** @brief One kernel of the chain: a pointer to its samples and their number. */
    struct StageKernel {
        const float *samples;
        size_t size;
    };

    CascadeConvolutionEngine() = default;
    ~CascadeConvolutionEngine() = default;

    /**
     * @brief FFT size needed for a chain, in samples.
     *
     * It is the smallest power of two that is >= (numStages + 1) * blockSize - numStages, and at
     * least 4 (the smallest size the uniform partitioning strategy uses too).
     * @param blockSize Samples per process() call (1 to kMaxBlockSize).
     * @param numStages Number of kernels in the chain (1 to kMaxStages).
     * @throws std::invalid_argument if an argument is out of range.
     */
    static size_t requiredFftSize(size_t blockSize, size_t numStages);

    /**
     * @brief Cut every kernel into partitions, transform them and allocate every buffer that
     *        process() needs.
     *
     * This is the only call that allocates, so it must not be made from an audio thread. It
     * discards any previous state. Strong exception guarantee: if it throws, the engine keeps
     * its previous state.
     * @param kernels The kernels in the order they are applied (copied, so they may be freed
     *        afterwards). The order does not change the result, only the way the work is split.
     * @param blockSize Number of samples per process() call (any value >= 1).
     * @throws std::invalid_argument if the list is empty or longer than kMaxStages, a kernel
     *         pointer is null, a kernel size is zero, or the block size is zero or too large.
     */
    void initialize(const std::vector<StageKernel> &kernels, size_t blockSize);

    /**
     * @brief Convolve one block of the input stream with the whole chain.
     *
     * Real-time safe: no allocation, no locks. input and output may be the same buffer.
     * @param input numSamples input samples.
     * @param output Receives numSamples output samples.
     * @param numSamples Must equal the block size passed to initialize().
     * @throws std::logic_error if the engine is not initialized.
     * @throws std::invalid_argument if numSamples differs from the block size or a pointer is
     *         null.
     */
    void process(const float *input, float *output, size_t numSamples);

    /**
     * @brief Forget all audio history (input blocks, stage outputs and pending tail) but keep
     *        the kernels. It never allocates.
     */
    void reset();

    /** @brief Number of kernels in the chain, or 0 if not initialized. */
    size_t getNumStages() const { return m_stages.size(); }

    /** @brief Block size given to initialize(), or 0 if not initialized. */
    size_t getBlockSize() const { return m_blockSize; }

    /** @brief FFT size in use, or 0 if not initialized. */
    size_t getFftSize() const { return m_fftSize; }

    /**
     * @brief Length of the kernel of one stage.
     * @throws std::out_of_range if stage is not smaller than getNumStages().
     */
    size_t getKernelSize(size_t stage) const { return m_stages.at(stage).kernelSize; }

  private:
    /** One half-spectrum of a real FFT (fftSize / 2 + 1 complex bins). */
    using Spectrum = std::vector<std::complex<float>>;

    /** One kernel of the chain with the frequency-domain delay line that feeds it. */
    struct Stage {
        size_t kernelSize = 0;
        size_t numPartitions = 0;

        /** Spectrum of each partition of this stage's kernel; computed once in initialize(). */
        std::vector<Spectrum> kernelSpectra;

        /**
         * Ring buffer with one spectrum per partition, holding the last blocks that arrived at
         * this stage (input blocks for stage 0, the output frames of the previous stage for the
         * others). The slot at newestSlot holds the current block; walking forward (with
         * wrap-around) from it reaches progressively older blocks.
         */
        std::vector<Spectrum> ring;
        size_t newestSlot = 0;
    };

    size_t m_blockSize = 0;
    size_t m_fftSize = 0;
    bool m_initialized = false;

    std::unique_ptr<KissFFTWrapper> m_fft;
    std::vector<Stage> m_stages;

    /** Sum of the last stage for the current block; the input of the inverse FFT. */
    Spectrum m_accumSpectrum;

    /** fftSize samples: first holds the zero-padded input block, then the inverse FFT result. */
    std::vector<float> m_timeBuffer;

    /** The (fftSize - blockSize) samples of earlier results that spill over into later blocks. */
    std::vector<float> m_tail;
};

} // namespace gyrus
