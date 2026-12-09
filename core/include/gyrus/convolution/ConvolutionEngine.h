#pragma once

#include <cstddef>
#include <vector>

namespace gyrus {

/**
 * @brief Abstract interface for convolution engines.
 *
 * A ConvolutionEngine performs FFT-based convolution between an input signal
 * and a kernel (impulse response), one audio block at a time.
 */
class ConvolutionEngine {
  public:
    virtual ~ConvolutionEngine() = default;

    /**
     * @brief Initialize the engine with a kernel.
     *
     * This is the only call that may allocate memory, so it must not be made from an audio
     * thread. It discards any previous state. If it throws, the engine keeps its previous
     * configuration.
     * @param kernel Pointer to kernel samples.
     * @param kernelSize Number of samples in the kernel.
     * @param blockSize Audio block size (samples per processing cycle).
     * @throws std::invalid_argument if an argument is invalid.
     */
    virtual void initialize(const float *kernel, size_t kernelSize, size_t blockSize) = 0;

    /**
     * @brief Process one block of audio.
     *
     * Implementations must not allocate memory here, so the call is safe on an audio thread.
     * @param input Input signal block.
     * @param output Output signal block (same size as input). It may be the same buffer as
     *        input (in-place processing), but must not partially overlap it.
     * @param numSamples Number of samples to process; must equal the block size given to
     *        initialize().
     * @throws std::invalid_argument if numSamples differs from the block size or a pointer is
     *         null.
     * @throws std::logic_error if the engine has not been initialized.
     */
    virtual void process(const float *input, float *output, size_t numSamples) = 0;

    /**
     * @brief Reset internal state (clear buffers).
     */
    virtual void reset() = 0;

    /**
     * @brief Get the current kernel size.
     */
    virtual size_t getKernelSize() const = 0;

    /**
     * @brief Get the block size.
     */
    virtual size_t getBlockSize() const = 0;
};

} // namespace gyrus
