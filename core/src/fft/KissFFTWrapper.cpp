#include "gyrus/fft/KissFFTWrapper.h"

#include <kiss_fftr.h>

#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace gyrus {

KissFFTWrapper::KissFFTWrapper(size_t fftSize)
    : m_fftSize(fftSize), m_forwardCfg(nullptr), m_inverseCfg(nullptr) {
    // Validate up front: KissFFT reports an odd size only by printing to stderr, which tells
    // the caller nothing useful.
    if (fftSize < 2 || fftSize % 2 != 0) {
        throw std::invalid_argument("FFT size must be an even number >= 2");
    }
    if (fftSize > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("FFT size is too large");
    }

    m_forwardCfg = kiss_fftr_alloc(static_cast<int>(m_fftSize), 0, nullptr, nullptr);
    m_inverseCfg = kiss_fftr_alloc(static_cast<int>(m_fftSize), 1, nullptr, nullptr);

    if (!m_forwardCfg || !m_inverseCfg) {
        // The destructor does not run when a constructor throws, so release what was allocated.
        std::free(m_forwardCfg);
        std::free(m_inverseCfg);
        throw std::runtime_error("Failed to allocate KissFFT configuration");
    }
}

KissFFTWrapper::~KissFFTWrapper() {
    std::free(m_forwardCfg);
    std::free(m_inverseCfg);
}

void KissFFTWrapper::forward(const std::vector<float> &input,
                             std::vector<std::complex<float>> &output) {
    if (input.size() != m_fftSize) {
        throw std::invalid_argument("Input size must match FFT size");
    }
    // KissFFT writes fftSize / 2 + 1 bins; a smaller buffer would be overrun.
    if (output.size() < getComplexSize(m_fftSize)) {
        throw std::invalid_argument("Output must hold at least fftSize / 2 + 1 bins");
    }

    kiss_fftr(static_cast<kiss_fftr_cfg>(m_forwardCfg), input.data(),
              reinterpret_cast<kiss_fft_cpx *>(output.data()));
}

void KissFFTWrapper::inverse(const std::vector<std::complex<float>> &input,
                             std::vector<float> &output) {
    if (output.size() != m_fftSize) {
        throw std::invalid_argument("Output size must match FFT size");
    }
    // KissFFT reads fftSize / 2 + 1 bins; a smaller buffer would be read out of bounds.
    if (input.size() < getComplexSize(m_fftSize)) {
        throw std::invalid_argument("Input must hold at least fftSize / 2 + 1 bins");
    }

    kiss_fftri(static_cast<kiss_fftr_cfg>(m_inverseCfg),
               reinterpret_cast<const kiss_fft_cpx *>(input.data()), output.data());

    // kiss_fftri does not normalize, so apply the 1 / N scaling here.
    const float scale = 1.0f / static_cast<float>(m_fftSize);
    for (size_t i = 0; i < m_fftSize; ++i) {
        output[i] *= scale;
    }
}

size_t KissFFTWrapper::getComplexSize(size_t realSize) const {
    return (realSize / 2) + 1;
}

} // namespace gyrus
