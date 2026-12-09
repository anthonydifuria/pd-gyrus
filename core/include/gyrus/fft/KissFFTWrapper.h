#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include "gyrus/fft/FFTWrapper.h"

namespace gyrus {

/**
 * @brief FFTWrapper implementation backed by KissFFT's real-input transforms.
 *
 * Conventions:
 * - The FFT size must be an even number >= 2 (a requirement of KissFFT's real transform).
 *   Powers of two are recommended: they use KissFFT's radix-2/4 butterflies, which never
 *   allocate memory while transforming, so they are safe to use on an audio thread.
 * - A real signal of N samples has N / 2 + 1 distinct spectrum bins.
 * - inverse() divides by N, so inverse(forward(x)) reproduces x.
 * - An instance owns its KissFFT plans, which contain scratch memory: it is not thread-safe
 *   and it cannot be copied.
 */
class KissFFTWrapper : public FFTWrapper {
  public:
    /**
     * @brief Create the forward and inverse plans for one transform length.
     * @param fftSize Number of real samples per transform (even, >= 2).
     * @throws std::invalid_argument if fftSize is odd, too small or too large.
     * @throws std::runtime_error if KissFFT cannot allocate its plans.
     */
    explicit KissFFTWrapper(size_t fftSize);

    /** @brief Release the KissFFT plans. */
    ~KissFFTWrapper() override;

    // The plans are raw owning pointers, so a copy would free them twice.
    KissFFTWrapper(const KissFFTWrapper &) = delete;
    KissFFTWrapper &operator=(const KissFFTWrapper &) = delete;

    /**
     * @brief Real-to-complex forward transform.
     * @param input Exactly fftSize real samples.
     * @param output At least fftSize / 2 + 1 bins; only those bins are written.
     * @throws std::invalid_argument if a buffer has the wrong size.
     */
    void forward(const std::vector<float> &input,
                 std::vector<std::complex<float>> &output) override;

    /**
     * @brief Complex-to-real inverse transform (scaled by 1 / fftSize).
     * @param input At least fftSize / 2 + 1 bins.
     * @param output Exactly fftSize real samples.
     * @throws std::invalid_argument if a buffer has the wrong size.
     */
    void inverse(const std::vector<std::complex<float>> &input,
                 std::vector<float> &output) override;

    /** @brief Number of spectrum bins of a real signal of realSize samples (realSize / 2 + 1). */
    size_t getComplexSize(size_t realSize) const override;

  private:
    size_t m_fftSize;
    void *m_forwardCfg; // Opaque pointer to kiss_fftr_cfg
    void *m_inverseCfg; // Opaque pointer to kiss_fftr_cfg
};

} // namespace gyrus
