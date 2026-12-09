#pragma once

#include <complex>
#include <cstddef>
#include <vector>

namespace gyrus {

/**
 * @brief Abstract interface for Fast Fourier Transform operations.
 *
 * This allows the DSP core to remain independent of the specific
 * FFT library implementation (e.g., KissFFT, FFTW, pffft).
 */
class FFTWrapper {
  public:
    virtual ~FFTWrapper() = default;

    /**
     * @brief Perform Forward FFT on real-valued input.
     * @param input Real-valued input signal.
     * @param output Complex-valued frequency domain output.
     */
    virtual void forward(const std::vector<float> &input,
                         std::vector<std::complex<float>> &output) = 0;

    /**
     * @brief Perform Inverse FFT to real-valued output.
     *
     * The result is scaled by 1 / fftSize, so inverse(forward(x)) reproduces x.
     * @param input Complex-valued frequency domain input.
     * @param output Real-valued time domain output.
     */
    virtual void inverse(const std::vector<std::complex<float>> &input,
                         std::vector<float> &output) = 0;

    /**
     * @brief Get the expected size of the complex output for a given real input size.
     */
    virtual size_t getComplexSize(size_t realSize) const = 0;
};

} // namespace gyrus