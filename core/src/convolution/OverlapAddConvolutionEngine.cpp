#include "gyrus/convolution/OverlapAddConvolutionEngine.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "gyrus/partitioning/PartitionPlan.h"
#include "gyrus/partitioning/UniformPartitioning.h"

namespace gyrus {

namespace {

// The uniform strategy does not use the sample rate, but PartitionConfig requires a value.
constexpr size_t kPlanningSampleRate = 48000;

/**
 * @brief Complex multiply-accumulate: acc[i] += a[i] * b[i] for every bin.
 *
 * The arithmetic is written out on purpose: operator* of std::complex adds NaN/infinity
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

} // namespace

void OverlapAddConvolutionEngine::initialize(const float *kernel, size_t kernelSize,
                                             size_t blockSize) {
    if (kernel == nullptr)
        throw std::invalid_argument("Kernel pointer is null");
    if (kernelSize == 0)
        throw std::invalid_argument("Kernel size must be > 0");
    if (blockSize == 0)
        throw std::invalid_argument("Block size must be > 0");

    // Ask the uniform strategy how to cut the kernel into partitions.
    UniformPartitioning strategy;
    PartitionConfig config;
    config.kernelSize = kernelSize;
    config.blockSize = blockSize;
    config.sampleRate = kPlanningSampleRate;
    config.maxPartitions = 0; // no limit
    const PartitionPlan plan = strategy.buildPlan(config);
    const std::vector<Partition> &partitions = plan.partitions();

    if (partitions.empty() || !plan.validate(kernelSize))
        throw std::runtime_error("Partition plan is invalid");

    // The frequency-domain delay line only works when partition p starts exactly p blocks into
    // the kernel and every partition shares one FFT size. Reject any other kind of plan.
    const size_t fftSize = partitions.front().fftSize;
    for (size_t p = 0; p < partitions.size(); ++p) {
        const Partition &partition = partitions[p];
        if (partition.startSample != p * blockSize || partition.length() > blockSize ||
            partition.fftSize != fftSize) {
            throw std::runtime_error(
                "OverlapAddConvolutionEngine requires a uniform plan with one block per partition");
        }
    }
    if (fftSize < 2 * blockSize)
        throw std::runtime_error("FFT size is too small for the block size");

    // Build the new state in local variables first and only commit it at the end, so that an
    // exception (for example std::bad_alloc) leaves the engine exactly as it was.
    auto fft = std::make_unique<KissFFTWrapper>(fftSize);
    const size_t numPartitions = partitions.size();
    const size_t numBins = fft->getComplexSize(fftSize);

    // Transform every kernel partition (zero-padded to the FFT size) once.
    std::vector<Spectrum> kernelSpectra(numPartitions, Spectrum(numBins));
    std::vector<float> padded(fftSize);
    for (size_t p = 0; p < numPartitions; ++p) {
        const Partition &partition = partitions[p];
        std::fill(padded.begin(), padded.end(), 0.0f);
        std::copy(kernel + partition.startSample, kernel + partition.endSample, padded.begin());
        fft->forward(padded, kernelSpectra[p]);
    }

    std::vector<Spectrum> inputSpectra(numPartitions, Spectrum(numBins));
    Spectrum accumSpectrum(numBins);
    std::vector<float> timeBuffer(fftSize);
    std::vector<float> overlap(blockSize);

    // Commit. Nothing below can throw.
    m_kernelSize = kernelSize;
    m_blockSize = blockSize;
    m_fftSize = fftSize;
    m_numPartitions = numPartitions;
    m_fft = std::move(fft);
    m_kernelSpectra = std::move(kernelSpectra);
    m_inputSpectra = std::move(inputSpectra);
    m_accumSpectrum = std::move(accumSpectrum);
    m_timeBuffer = std::move(timeBuffer);
    m_overlap = std::move(overlap);
    m_newestSlot = 0;
    m_initialized = true;
}

void OverlapAddConvolutionEngine::process(const float *input, float *output, size_t numSamples) {
    if (!m_initialized)
        throw std::logic_error("Engine is not initialized");
    if (numSamples != m_blockSize)
        throw std::invalid_argument("numSamples must equal blockSize");
    if (input == nullptr || output == nullptr)
        throw std::invalid_argument("Input and output pointers must not be null");

    const size_t numBins = m_accumSpectrum.size();

    // 1. Copy the new block into the time buffer and zero-pad it to the FFT size. All input is
    //    read here, before any output is written, which is what makes in-place use safe.
    std::copy(input, input + m_blockSize, m_timeBuffer.begin());
    std::fill(m_timeBuffer.begin() + m_blockSize, m_timeBuffer.end(), 0.0f);

    // 2. Move the ring buffer back by one slot: the slot that held the oldest block is reused
    //    for the current one, which makes it the newest.
    m_newestSlot = (m_newestSlot == 0 ? m_numPartitions : m_newestSlot) - 1;
    m_fft->forward(m_timeBuffer, m_inputSpectra[m_newestSlot]);

    // 3. Sum, over all partitions, (spectrum of block n-p) * (spectrum of kernel partition p).
    //    Partition p is applied to the block that arrived p calls ago, which is p slots forward
    //    from the newest one.
    std::fill(m_accumSpectrum.begin(), m_accumSpectrum.end(), std::complex<float>(0.0f, 0.0f));
    size_t slot = m_newestSlot;
    for (size_t p = 0; p < m_numPartitions; ++p) {
        multiplyAccumulate(m_inputSpectra[slot].data(), m_kernelSpectra[p].data(),
                           m_accumSpectrum.data(), numBins);
        if (++slot == m_numPartitions)
            slot = 0;
    }

    // 4. A single inverse FFT turns the sum back into time-domain samples. The wrapper already
    //    scales by 1 / fftSize.
    m_fft->inverse(m_accumSpectrum, m_timeBuffer);

    // 5. Overlap-add: the first block of samples is final once the tail left over from the
    //    previous call is added. The next blockSize samples are the new tail.
    for (size_t i = 0; i < m_blockSize; ++i) {
        output[i] = m_timeBuffer[i] + m_overlap[i];
    }
    std::copy(m_timeBuffer.begin() + m_blockSize, m_timeBuffer.begin() + 2 * m_blockSize,
              m_overlap.begin());
}

void OverlapAddConvolutionEngine::reset() {
    for (Spectrum &spectrum : m_inputSpectra) {
        std::fill(spectrum.begin(), spectrum.end(), std::complex<float>(0.0f, 0.0f));
    }
    std::fill(m_overlap.begin(), m_overlap.end(), 0.0f);
    m_newestSlot = 0;
}

} // namespace gyrus
