#include "gyrus/convolution/LiveKernelConvolutionEngine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gyrus {

namespace {

// Smallest FFT size used, the same as the other engines: KissFFT's real transform runs a complex
// FFT of half the length, and a size of 4 keeps that on its fixed radix-2/4 butterflies, which
// never allocate.
constexpr size_t kMinFftSize = 4;

/** @brief Smallest power of two that is >= value (1 for 0). */
size_t nextPowerOfTwo(size_t value) {
    size_t power = 1;
    while (power < value) {
        power <<= 1;
    }
    return power;
}

/**
 * @brief Complex multiply-accumulate: acc[i] += a[i] * b[i] for every bin.
 *
 * The arithmetic is written out on purpose: operator* of std::complex adds NaN/infinity
 * handling that makes this inner loop several times slower and prevents vectorization (the same
 * loop as in OverlapAddConvolutionEngine).
 */
void multiplyAccumulate(const std::complex<float> *a, const std::complex<float> *b,
                        std::complex<float> *acc, size_t numBins) {
    for (size_t i = 0; i < numBins; ++i) {
        const float aRe = a[i].real();
        const float aIm = a[i].imag();
        const float bRe = b[i].real();
        const float bIm = b[i].imag();
        acc[i] = std::complex<float>(acc[i].real() + aRe * bRe - aIm * bIm,
                                     acc[i].imag() + aRe * bIm + aIm * bRe);
    }
}

/**
 * @brief Copy a block into the start of a buffer, replacing every sample that is not finite by 0,
 *        and zero the rest of the buffer.
 */
void loadPadded(const float *block, size_t blockSize, std::vector<float> &buffer) {
    for (size_t i = 0; i < blockSize; ++i) {
        buffer[i] = std::isfinite(block[i]) ? block[i] : 0.0f;
    }
    std::fill(buffer.begin() + static_cast<std::ptrdiff_t>(blockSize), buffer.end(), 0.0f);
}

} // namespace

void LiveKernelConvolutionEngine::initialize(size_t blockSize, size_t windowBlocks) {
    if (blockSize == 0)
        throw std::invalid_argument("Block size must be > 0");
    if (blockSize > kMaxBlockSize)
        throw std::invalid_argument("Block size is too large");
    if (windowBlocks == 0)
        throw std::invalid_argument("The kernel window must have at least one block");
    if (windowBlocks > kMaxWindowBlocks)
        throw std::invalid_argument("The kernel window has too many blocks");

    // A block convolved with a block gives 2 * blockSize - 1 samples, and the FFT must be at
    // least that long, otherwise the end of the result would wrap around onto its beginning.
    const size_t fftSize = std::max(kMinFftSize, nextPowerOfTwo(2 * blockSize - 1));
    const size_t numBins = fftSize / 2 + 1;

    // Two rings of spectra of complex floats dominate the memory. The size is checked before
    // anything is allocated.
    const double bytes = 2.0 * static_cast<double>(windowBlocks) * static_cast<double>(numBins) *
                         static_cast<double>(sizeof(std::complex<float>));
    if (bytes > kMaxMemoryBytes)
        throw std::invalid_argument("The kernel window needs too much memory for this block size");

    // Build the new state in local variables first and only commit it at the end, so that an
    // exception (for example std::bad_alloc) leaves the engine exactly as it was.
    auto fft = std::make_unique<KissFFTWrapper>(fftSize);
    std::vector<Spectrum> inputSpectra(windowBlocks, Spectrum(numBins));
    std::vector<Spectrum> kernelSpectra(windowBlocks, Spectrum(numBins));
    Spectrum accumSpectrum(numBins);
    std::vector<float> timeBuffer(fftSize);
    std::vector<float> kernelBuffer(fftSize);
    std::vector<float> overlap(blockSize);

    // Commit. Nothing below can throw.
    m_blockSize = blockSize;
    m_windowBlocks = windowBlocks;
    m_fftSize = fftSize;
    m_fft = std::move(fft);
    m_inputSpectra = std::move(inputSpectra);
    m_kernelSpectra = std::move(kernelSpectra);
    m_accumSpectrum = std::move(accumSpectrum);
    m_timeBuffer = std::move(timeBuffer);
    m_kernelBuffer = std::move(kernelBuffer);
    m_overlap = std::move(overlap);
    m_newestSlot = 0;
    m_initialized = true;
}

void LiveKernelConvolutionEngine::process(const float *input, const float *kernelInput,
                                          float *output, size_t numSamples) {
    if (!m_initialized)
        throw std::logic_error("Engine is not initialized");
    if (numSamples != m_blockSize)
        throw std::invalid_argument("numSamples must equal blockSize");
    if (input == nullptr || kernelInput == nullptr || output == nullptr)
        throw std::invalid_argument("Input, kernel and output pointers must not be null");

    const size_t numBins = m_accumSpectrum.size();
    const size_t window = m_windowBlocks;

    // 1. Copy both new blocks into their buffers and zero-pad them to the FFT size. Everything is
    //    read here, before any output is written, which is what makes in-place use safe.
    loadPadded(input, m_blockSize, m_timeBuffer);
    loadPadded(kernelInput, m_blockSize, m_kernelBuffer);

    // 2. Move both rings back by one slot: the slot that held the oldest block is reused for the
    //    current one, which makes it the newest.
    m_newestSlot = (m_newestSlot == 0 ? window : m_newestSlot) - 1;
    m_fft->forward(m_timeBuffer, m_inputSpectra[m_newestSlot]);
    m_fft->forward(m_kernelBuffer, m_kernelSpectra[m_newestSlot]);

    // 3. Sum, over the window, (spectrum of input block t - i) * (spectrum of kernel block
    //    t - window + 1 + i). Walking forward from the newest slot reaches older blocks, so the
    //    input slot of block t - i is i slots forward, and the kernel slot of block t - d is d
    //    slots forward, with d = window - 1 - i (it runs from the oldest kernel block to the
    //    newest as i grows).
    std::fill(m_accumSpectrum.begin(), m_accumSpectrum.end(), std::complex<float>(0.0f, 0.0f));
    size_t inputSlot = m_newestSlot;
    size_t kernelSlot = (m_newestSlot + window - 1) % window;
    for (size_t i = 0; i < window; ++i) {
        multiplyAccumulate(m_inputSpectra[inputSlot].data(), m_kernelSpectra[kernelSlot].data(),
                           m_accumSpectrum.data(), numBins);
        if (++inputSlot == window)
            inputSlot = 0;
        kernelSlot = (kernelSlot == 0 ? window : kernelSlot) - 1;
    }

    // 4. A single inverse FFT turns the sum back into time-domain samples. The wrapper already
    //    scales by 1 / fftSize.
    m_fft->inverse(m_accumSpectrum, m_timeBuffer);

    // 5. Overlap-add: the first block of samples is final once the tail left over from the
    //    previous call is added. The next blockSize samples are the new tail.
    for (size_t i = 0; i < m_blockSize; ++i) {
        output[i] = m_timeBuffer[i] + m_overlap[i];
    }
    std::copy(m_timeBuffer.begin() + static_cast<std::ptrdiff_t>(m_blockSize),
              m_timeBuffer.begin() + static_cast<std::ptrdiff_t>(2 * m_blockSize),
              m_overlap.begin());
}

void LiveKernelConvolutionEngine::reset() {
    for (Spectrum &spectrum : m_inputSpectra) {
        std::fill(spectrum.begin(), spectrum.end(), std::complex<float>(0.0f, 0.0f));
    }
    for (Spectrum &spectrum : m_kernelSpectra) {
        std::fill(spectrum.begin(), spectrum.end(), std::complex<float>(0.0f, 0.0f));
    }
    std::fill(m_overlap.begin(), m_overlap.end(), 0.0f);
    m_newestSlot = 0;
}

} // namespace gyrus
