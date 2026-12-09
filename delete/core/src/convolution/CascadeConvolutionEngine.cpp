#include "gyrus/convolution/CascadeConvolutionEngine.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace gyrus {

namespace {

// Smallest FFT size used, the same as the uniform partitioning strategy: KissFFT's real transform
// runs a complex FFT of half the length, so a size of 4 keeps that complex FFT on its fixed
// radix-2/4 butterflies, which never allocate.
constexpr size_t kMinFftSize = 4;

/**
 * @brief Complex multiply-accumulate: acc[i] += a[i] * b[i] for every bin.
 *
 * Same arithmetic as the function of the same name in OverlapAddConvolutionEngine.cpp (each file
 * keeps its own copy). It is written out on purpose: operator* of std::complex adds NaN/infinity
 * handling that makes this inner loop several times slower and prevents vectorization.
 * @param a First operand spectrum (numBins bins).
 * @param b Second operand spectrum (numBins bins).
 * @param acc Accumulator spectrum (numBins bins), updated in place.
 * @param numBins Number of complex bins.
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
 * @brief Step a ring-buffer position back by one slot, wrapping around.
 *
 * The slot that held the oldest entry becomes the newest one, so the new block overwrites it.
 * @param slot Current position.
 * @param numSlots Number of slots in the ring (> 0).
 * @return The previous position.
 */
size_t previousSlot(size_t slot, size_t numSlots) {
    return (slot == 0 ? numSlots : slot) - 1;
}

} // namespace

size_t CascadeConvolutionEngine::requiredFftSize(size_t blockSize, size_t numStages) {
    if (blockSize == 0 || blockSize > kMaxBlockSize)
        throw std::invalid_argument("Block size must be between 1 and 2^24");
    if (numStages == 0 || numStages > kMaxStages)
        throw std::invalid_argument("The number of stages must be between 1 and kMaxStages");

    // One block convolved with one partition is 2 * blockSize - 1 samples long, and every further
    // stage adds blockSize - 1 samples, so the whole chain needs this many samples.
    const size_t frameLength = blockSize + numStages * (blockSize - 1);

    size_t fftSize = kMinFftSize;
    while (fftSize < frameLength) {
        fftSize <<= 1;
    }
    return fftSize;
}

void CascadeConvolutionEngine::initialize(const std::vector<StageKernel> &kernels,
                                          size_t blockSize) {
    if (kernels.empty())
        throw std::invalid_argument("At least one kernel is required");
    if (kernels.size() > kMaxStages)
        throw std::invalid_argument("Too many kernels in the chain");
    if (blockSize == 0)
        throw std::invalid_argument("Block size must be > 0");
    if (blockSize > kMaxBlockSize)
        throw std::invalid_argument("Block size is too large");
    for (const StageKernel &kernel : kernels) {
        if (kernel.samples == nullptr)
            throw std::invalid_argument("Kernel pointer is null");
        if (kernel.size == 0)
            throw std::invalid_argument("Kernel size must be > 0");
    }

    const size_t fftSize = requiredFftSize(blockSize, kernels.size());
    // The overlap-add below needs room for at least one whole block of tail. The size always
    // satisfies this; the check documents the assumption.
    if (fftSize < 2 * blockSize)
        throw std::runtime_error("FFT size is too small for the block size");

    // Build the new state in local variables first and only commit it at the end, so that an
    // exception (for example std::bad_alloc) leaves the engine exactly as it was.
    auto fft = std::make_unique<KissFFTWrapper>(fftSize);
    const size_t numBins = fft->getComplexSize(fftSize);

    std::vector<Stage> stages(kernels.size());
    std::vector<float> padded(fftSize);
    for (size_t s = 0; s < kernels.size(); ++s) {
        const StageKernel &kernel = kernels[s];
        Stage &stage = stages[s];

        // Partition p covers kernel samples [p * blockSize, (p + 1) * blockSize); the last one
        // may be shorter. (Written so that it cannot overflow for any kernel size.)
        stage.kernelSize = kernel.size;
        stage.numPartitions = kernel.size / blockSize + (kernel.size % blockSize != 0 ? 1 : 0);
        stage.kernelSpectra.assign(stage.numPartitions, Spectrum(numBins));
        stage.ring.assign(stage.numPartitions, Spectrum(numBins));
        stage.newestSlot = 0;

        // Transform every partition (zero-padded to the FFT size) once.
        for (size_t p = 0; p < stage.numPartitions; ++p) {
            const size_t start = p * blockSize;
            const size_t end = std::min(start + blockSize, kernel.size);
            std::fill(padded.begin(), padded.end(), 0.0f);
            std::copy(kernel.samples + start, kernel.samples + end, padded.begin());
            fft->forward(padded, stage.kernelSpectra[p]);
        }
    }

    Spectrum accumSpectrum(numBins);
    std::vector<float> timeBuffer(fftSize);
    std::vector<float> tail(fftSize - blockSize);

    // Commit. Nothing below can throw.
    m_blockSize = blockSize;
    m_fftSize = fftSize;
    m_fft = std::move(fft);
    m_stages = std::move(stages);
    m_accumSpectrum = std::move(accumSpectrum);
    m_timeBuffer = std::move(timeBuffer);
    m_tail = std::move(tail);
    m_initialized = true;
}

void CascadeConvolutionEngine::process(const float *input, float *output, size_t numSamples) {
    if (!m_initialized)
        throw std::logic_error("Engine is not initialized");
    if (numSamples != m_blockSize)
        throw std::invalid_argument("numSamples must equal blockSize");
    if (input == nullptr || output == nullptr)
        throw std::invalid_argument("Input and output pointers must not be null");

    const size_t numBins = m_accumSpectrum.size();
    const size_t numStages = m_stages.size();

    // 1. Copy the new block into the time buffer and zero-pad it to the FFT size. All input is
    //    read here, before any output is written, which is what makes in-place use safe.
    std::copy(input, input + m_blockSize, m_timeBuffer.begin());
    std::fill(m_timeBuffer.begin() + m_blockSize, m_timeBuffer.end(), 0.0f);

    // 2. The only forward FFT: the spectrum of the block goes into the newest slot of the ring
    //    of the first stage (the slot that held its oldest block is reused).
    Stage &first = m_stages.front();
    first.newestSlot = previousSlot(first.newestSlot, first.numPartitions);
    m_fft->forward(m_timeBuffer, first.ring[first.newestSlot]);

    // 3. Run the stages in order. Stage s sums, over its partitions p, (spectrum that arrived p
    //    blocks ago) * (spectrum of partition p). Partition p is applied to the block that
    //    arrived p calls ago, which is p slots forward from the newest one. The sum is the
    //    spectrum of the output frame of the stage: it goes straight into the ring of the next
    //    stage, or into the final accumulator after the last stage.
    for (size_t s = 0; s < numStages; ++s) {
        Stage &stage = m_stages[s];

        Spectrum *sum = &m_accumSpectrum;
        if (s + 1 < numStages) {
            Stage &next = m_stages[s + 1];
            next.newestSlot = previousSlot(next.newestSlot, next.numPartitions);
            sum = &next.ring[next.newestSlot];
        }

        std::fill(sum->begin(), sum->end(), std::complex<float>(0.0f, 0.0f));
        size_t slot = stage.newestSlot;
        for (size_t p = 0; p < stage.numPartitions; ++p) {
            multiplyAccumulate(stage.ring[slot].data(), stage.kernelSpectra[p].data(), sum->data(),
                               numBins);
            if (++slot == stage.numPartitions)
                slot = 0;
        }
    }

    // 4. The only inverse FFT turns the final sum back into time-domain samples. The wrapper
    //    already scales by 1 / fftSize.
    m_fft->inverse(m_accumSpectrum, m_timeBuffer);

    // 5. Overlap-add. The first block of samples is final once the tail left over from the
    //    previous calls is added. Everything after it becomes the new tail: it is the old tail
    //    moved forward by one block plus the rest of this result.
    const size_t tailSize = m_tail.size();
    for (size_t i = 0; i < m_blockSize; ++i) {
        output[i] = m_timeBuffer[i] + m_tail[i];
    }
    for (size_t i = 0; i < tailSize; ++i) {
        const size_t source = m_blockSize + i;
        const float carried = source < tailSize ? m_tail[source] : 0.0f;
        m_tail[i] = m_timeBuffer[source] + carried;
    }
}

void CascadeConvolutionEngine::reset() {
    for (Stage &stage : m_stages) {
        for (Spectrum &spectrum : stage.ring) {
            std::fill(spectrum.begin(), spectrum.end(), std::complex<float>(0.0f, 0.0f));
        }
        stage.newestSlot = 0;
    }
    std::fill(m_tail.begin(), m_tail.end(), 0.0f);
}

} // namespace gyrus
