#include "gyrus/convolution/NetworkConvolutionEngine.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "gyrus/fft/KissFFTWrapper.h"

#if defined(__GNUC__) || defined(__clang__)
#define GYRUS_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define GYRUS_RESTRICT __restrict
#else
#define GYRUS_RESTRICT
#endif

namespace gyrus {

namespace {

// Smallest FFT size used, the same as the other engines (see CascadeConvolutionEngine.cpp).
constexpr size_t kMinFftSize = 4;

// Values smaller than this are set to zero when a loop stores a piece. A loop that decays would
// otherwise fall into the subnormal range, where many processors are far slower.
constexpr float kFlushToZero = 1.0e-30f;

/** @brief A coefficient that is not finite counts as 0. */
float finiteOrZero(float value) {
    return std::isfinite(value) ? value : 0.0f;
}

/**
 * @brief The last pieces of one signal, newest first: a ring buffer with one slot per piece.
 *
 * A piece is the half-spectrum of a real FFT stored as two planes: numBins real parts followed by
 * numBins imaginary parts (pieceSize floats). The planar layout lets the compiler vectorize the
 * multiply-accumulate loop. A slot that was never written holds zeros, so reading further back
 * than count pieces gives silence.
 */
struct Ring {
    std::vector<float> data;
    size_t slots = 0;
    size_t pieceSize = 0;
    size_t newest = 0;
    size_t count = 0; // Pieces pushed since the last clear, at most slots.

    // Pushes since the newest piece that may be non-zero (slots or more: all pieces are zero).
    size_t nonZeroAge = 0;

    void allocate(size_t numSlots, size_t floatsPerPiece) {
        slots = numSlots;
        pieceSize = floatsPerPiece;
        data.assign(numSlots * floatsPerPiece, 0.0f);
        newest = 0;
        count = 0;
        nonZeroAge = numSlots;
    }

    void clear() {
        std::fill(data.begin(), data.end(), 0.0f);
        newest = 0;
        count = 0;
        nonZeroAge = slots;
    }

    /**
     * @brief Make room for a new piece and return it; the oldest piece is overwritten.
     * @param maybeNonZero False if the caller knows the piece is exactly zero: the slot is then
     *        zeroed here. If true, the caller must overwrite the whole slot.
     */
    float *push(bool maybeNonZero) {
        newest = (newest + 1 == slots) ? 0 : newest + 1;
        if (count < slots)
            ++count;
        float *piece = data.data() + newest * pieceSize;
        if (maybeNonZero) {
            nonZeroAge = 0;
        } else {
            nonZeroAge = std::min(nonZeroAge + 1, slots);
            std::fill(piece, piece + pieceSize, 0.0f);
        }
        return piece;
    }

    /** @brief The piece pushed `age` pushes ago (0 is the newest); age must be < slots. */
    const float *get(size_t age) const {
        const size_t slot = newest >= age ? newest - age : newest + slots - age;
        return data.data() + slot * pieceSize;
    }

    /** @brief True if every piece in the ring is known to be zero. */
    bool allZero() const { return nonZeroAge >= slots; }
};

/** @brief Complex multiply-accumulate on planar pieces: acc += u * v for every bin. */
void multiplyAccumulate(float *GYRUS_RESTRICT acc, const float *GYRUS_RESTRICT u,
                        const float *GYRUS_RESTRICT v, size_t numBins) {
    float *GYRUS_RESTRICT accRe = acc;
    float *GYRUS_RESTRICT accIm = acc + numBins;
    const float *GYRUS_RESTRICT uRe = u;
    const float *GYRUS_RESTRICT uIm = u + numBins;
    const float *GYRUS_RESTRICT vRe = v;
    const float *GYRUS_RESTRICT vIm = v + numBins;
    for (size_t k = 0; k < numBins; ++k) {
        accRe[k] += uRe[k] * vRe[k] - uIm[k] * vIm[k];
        accIm[k] += uRe[k] * vIm[k] + uIm[k] * vRe[k];
    }
}

/** @brief dst = base + gain * c, element by element, with tiny results set to zero. */
void combine(float *GYRUS_RESTRICT dst, const float *GYRUS_RESTRICT base, float gain,
             const float *GYRUS_RESTRICT c, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float value = base[i] + gain * c[i];
        dst[i] = std::fabs(value) < kFlushToZero ? 0.0f : value;
    }
}

/** @brief dst = gain * c, element by element, with tiny results set to zero. */
void scaleInto(float *GYRUS_RESTRICT dst, float gain, const float *GYRUS_RESTRICT c, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float value = gain * c[i];
        dst[i] = std::fabs(value) < kFlushToZero ? 0.0f : value;
    }
}

} // namespace

/** @brief All buffers and state of the engine; replaced as a whole by initialize*(). */
struct NetworkConvolutionEngine::Impl {
    KernelMode mode;
    size_t blockSize;
    size_t fftSize;
    size_t numBins = 0;
    size_t pieceSize = 0; // Floats per piece: 2 * numBins.
    size_t partitions;    // P: window length in blocks.
    size_t kernelSize = 0;

    std::unique_ptr<KissFFTWrapper> fft;

    // Pieces of the signals that are kept for the convolutions. Each ring holds P pieces.
    Ring x;  // IN
    Ring a1; // A1
    Ring w;  // WET (the output of CONV3)
    Ring a2; // A2
    Ring d;  // Stream mode: B2. File mode: g4 * CONV4, the part of B2 that is not the kernel.
    Ring b1; // B1
    Ring q;  // Stream mode: KERNEL.

    // File mode: partition spectra of the kernel, and the recorded first P pieces of B1.
    std::vector<float> kernelPieces;
    std::vector<float> kernelWindow;

    // Output pieces of CONV1, CONV2, CONV4 and CONV5 (CONV3 goes straight into ring w).
    std::vector<float> c1, c2, c4, c5;

    std::vector<std::complex<float>> spectrum; // Interleaved half-spectrum for the FFT wrapper.
    std::vector<float> timeBuffer;             // fftSize samples.
    std::vector<float> tails[kNumOutputs];     // fftSize - blockSize samples each.

    // File mode: blocks since B1 started (it starts again when g5 changes).
    std::uint64_t bTime = 0;
    float lastG5 = 0.0f;
    bool lastG5Valid = false;

    Impl(KernelMode kernelMode, size_t block, size_t fftMultiplier, size_t numPartitions)
        : mode(kernelMode), blockSize(block),
          fftSize(NetworkConvolutionEngine::fftSizeFor(block, fftMultiplier)),
          partitions(numPartitions) {
        if (partitions == 0 || partitions > kMaxPartitions)
            throw std::invalid_argument("The window must be between 1 and kMaxPartitions blocks");

        numBins = fftSize / 2 + 1;
        pieceSize = 2 * numBins;

        // Rings: x, a1, w, a2, d, b1 always, plus q (stream mode) or the two kernel arrays.
        const double numArrays = mode == KernelMode::Stream ? 7.0 : 8.0;
        const double bytes = numArrays * static_cast<double>(partitions) *
                             static_cast<double>(pieceSize) * sizeof(float);
        if (bytes > kMaxMemoryBytes)
            throw std::invalid_argument("The configuration needs too much memory");

        fft = std::make_unique<KissFFTWrapper>(fftSize);

        x.allocate(partitions, pieceSize);
        a1.allocate(partitions, pieceSize);
        w.allocate(partitions, pieceSize);
        a2.allocate(partitions, pieceSize);
        d.allocate(partitions, pieceSize);
        b1.allocate(partitions, pieceSize);
        if (mode == KernelMode::Stream) {
            q.allocate(partitions, pieceSize);
        } else {
            kernelPieces.assign(partitions * pieceSize, 0.0f);
            kernelWindow.assign(partitions * pieceSize, 0.0f);
        }

        c1.assign(pieceSize, 0.0f);
        c2.assign(pieceSize, 0.0f);
        c4.assign(pieceSize, 0.0f);
        c5.assign(pieceSize, 0.0f);
        spectrum.assign(numBins, std::complex<float>(0.0f, 0.0f));
        timeBuffer.assign(fftSize, 0.0f);
        for (std::vector<float> &tail : tails)
            tail.assign(fftSize - blockSize, 0.0f);
    }

    /** @brief Forget all audio; keep the kernel. */
    void clearState() {
        x.clear();
        a1.clear();
        w.clear();
        a2.clear();
        d.clear();
        b1.clear();
        if (mode == KernelMode::Stream)
            q.clear();
        else
            std::fill(kernelWindow.begin(), kernelWindow.end(), 0.0f);

        std::fill(c1.begin(), c1.end(), 0.0f);
        std::fill(c2.begin(), c2.end(), 0.0f);
        std::fill(c4.begin(), c4.end(), 0.0f);
        std::fill(c5.begin(), c5.end(), 0.0f);
        for (std::vector<float> &tail : tails)
            std::fill(tail.begin(), tail.end(), 0.0f);

        bTime = 0;
        lastG5Valid = false;
    }

    /** @brief Forward FFT of one block of samples (zero-padded) into a planar piece. */
    void forwardPiece(const float *samples, size_t count, float *piece) {
        std::copy(samples, samples + count, timeBuffer.begin());
        std::fill(timeBuffer.begin() + static_cast<std::ptrdiff_t>(count), timeBuffer.end(), 0.0f);
        fft->forward(timeBuffer, spectrum);
        for (size_t k = 0; k < numBins; ++k) {
            piece[k] = spectrum[k].real();
            piece[numBins + k] = spectrum[k].imag();
        }
    }

    /** @brief Cut the kernel into partitions of one block and transform each of them. */
    void loadKernel(const float *kernel, size_t size) {
        kernelSize = size;
        for (size_t p = 0; p < partitions; ++p) {
            const size_t start = p * blockSize;
            const size_t end = std::min(start + blockSize, size);
            forwardPiece(kernel + start, end - start, kernelPieces.data() + p * pieceSize);
        }
    }

    /**
     * @brief Inverse FFT of a piece, then overlap-add: the first block of the result plus the
     *        tail left by the earlier blocks is the output; the rest becomes the new tail.
     */
    void emitOutput(const float *piece, std::vector<float> &tail, float *out) {
        for (size_t k = 0; k < numBins; ++k)
            spectrum[k] = std::complex<float>(piece[k], piece[numBins + k]);
        fft->inverse(spectrum, timeBuffer);

        const size_t tailSize = tail.size();
        for (size_t i = 0; i < blockSize; ++i)
            out[i] = timeBuffer[i] + tail[i];
        for (size_t i = 0; i < tailSize; ++i) {
            const size_t source = blockSize + i;
            const float carried = source < tailSize ? tail[source] : 0.0f;
            tail[i] = timeBuffer[source] + carried;
        }
    }

    /**
     * @brief Rolling-window convolution of two streams: acc += sum over i of
     *        u[newest - i] * v[newest - (P - 1 - i)].
     *
     * Only the terms where both pieces exist are summed, and nothing is done if a ring holds
     * only zeros.
     */
    void accumulateRolling(float *acc, const Ring &u, const Ring &v) const {
        if (u.allZero() || v.allZero())
            return;
        const size_t first = partitions - v.count;
        const size_t last = std::min(partitions, u.count);
        for (size_t i = first; i < last; ++i)
            multiplyAccumulate(acc, u.get(i), v.get(partitions - 1 - i), numBins);
    }

    /** @brief Convolution with fixed partitions: acc += sum over i of u[newest - i] * fixed[i]. */
    void accumulateFixed(float *acc, const Ring &u, const float *fixed) const {
        if (u.allZero())
            return;
        const size_t last = std::min(partitions, u.count);
        for (size_t i = 0; i < last; ++i)
            multiplyAccumulate(acc, u.get(i), fixed + i * pieceSize, numBins);
    }
};

NetworkConvolutionEngine::NetworkConvolutionEngine() = default;
NetworkConvolutionEngine::~NetworkConvolutionEngine() = default;

size_t NetworkConvolutionEngine::fftSizeFor(size_t blockSize, size_t fftMultiplier) {
    if (blockSize == 0 || blockSize > kMaxBlockSize)
        throw std::invalid_argument("Block size must be between 1 and 2^24");
    if (fftMultiplier < kMinFftMultiplier || fftMultiplier > kMaxFftMultiplier)
        throw std::invalid_argument("The FFT multiplier must be between 2 and 64");

    // At most 2^24 * 64 = 2^30, so this cannot overflow.
    const size_t wanted = blockSize * fftMultiplier;
    size_t fftSize = kMinFftSize;
    while (fftSize < wanted)
        fftSize <<= 1;

    if (fftSize > kMaxFftSize)
        throw std::invalid_argument("The FFT size is too large");
    return fftSize;
}

void NetworkConvolutionEngine::initializeFile(const float *kernel, size_t kernelSize,
                                              size_t blockSize, size_t fftMultiplier) {
    if (kernel == nullptr)
        throw std::invalid_argument("Kernel pointer is null");
    if (kernelSize == 0)
        throw std::invalid_argument("Kernel size must be > 0");
    if (blockSize == 0)
        throw std::invalid_argument("Block size must be > 0");

    // Written so that it cannot overflow for any kernel size.
    const size_t partitions = kernelSize / blockSize + (kernelSize % blockSize != 0 ? 1 : 0);

    // Build the new state first and only commit it at the end, so that an exception (for example
    // std::bad_alloc) leaves the engine as it was.
    auto impl = std::make_unique<Impl>(KernelMode::File, blockSize, fftMultiplier, partitions);
    impl->loadKernel(kernel, kernelSize);
    m_impl = std::move(impl);
}

void NetworkConvolutionEngine::initializeStream(size_t blockSize, size_t fftMultiplier,
                                                size_t windowBlocks) {
    m_impl = std::make_unique<Impl>(KernelMode::Stream, blockSize, fftMultiplier, windowBlocks);
}

void NetworkConvolutionEngine::setCoefficients(float g1, float g2, float g4, float g5) {
    m_g1 = g1;
    m_g2 = g2;
    m_g4 = g4;
    m_g5 = g5;
}

void NetworkConvolutionEngine::process(const float *input, const float *kernelInput,
                                       float *const *outputs, size_t numSamples) {
    if (!m_impl)
        throw std::logic_error("Engine is not initialized");
    Impl &s = *m_impl;
    if (numSamples != s.blockSize)
        throw std::invalid_argument("numSamples must equal blockSize");
    if (input == nullptr || outputs == nullptr)
        throw std::invalid_argument("Input and output pointers must not be null");
    for (size_t k = 0; k < kNumOutputs; ++k) {
        if (outputs[k] == nullptr)
            throw std::invalid_argument("Output pointers must not be null");
    }
    const bool stream = s.mode == KernelMode::Stream;
    if (stream && kernelInput == nullptr)
        throw std::invalid_argument("Stream mode needs the kernel input");

    const float g1 = finiteOrZero(m_g1);
    const float g2 = finiteOrZero(m_g2);
    const float g4 = finiteOrZero(m_g4);
    const float g5 = finiteOrZero(m_g5);
    const size_t ps = s.pieceSize;

    // 1. Forward FFTs. All input is read here, before any output is written, which is what makes
    //    in-place use safe.
    float *x = s.x.push(true);
    s.forwardPiece(input, s.blockSize, x);
    float *q = nullptr;
    if (stream) {
        q = s.q.push(true);
        s.forwardPiece(kernelInput, s.blockSize, q);
    }

    // 2. CONV1(IN, A1) and A1 = IN + g1 * CONV1. A1 goes into its ring only after CONV1 has
    //    used the ring, so CONV1 sees A1 up to the previous block: the loop has one block of
    //    delay.
    std::fill(s.c1.begin(), s.c1.end(), 0.0f);
    s.accumulateRolling(s.c1.data(), s.x, s.a1);
    float *a1 = s.a1.push(true);
    combine(a1, x, g1, s.c1.data(), ps);

    // 3. CONV2(IN, WET) and A2 = A1 + g2 * CONV2. WET is still the one of the previous block.
    std::fill(s.c2.begin(), s.c2.end(), 0.0f);
    s.accumulateRolling(s.c2.data(), s.x, s.w);
    float *a2 = s.a2.push(true);
    combine(a2, a1, g2, s.c2.data(), ps);

    // 4. Kernel side: CONV5(KERNEL, B1), B1 = KERNEL + g5 * CONV5, CONV4(KERNEL, WET) and
    //    B2 = B1 + g4 * CONV4.
    std::fill(s.c5.begin(), s.c5.end(), 0.0f);
    std::fill(s.c4.begin(), s.c4.end(), 0.0f);
    if (stream) {
        s.accumulateRolling(s.c5.data(), s.b1, s.q);
        float *b1 = s.b1.push(true);
        combine(b1, q, g5, s.c5.data(), ps);

        s.accumulateRolling(s.c4.data(), s.w, s.q);
        float *d = s.d.push(true);
        combine(d, b1, g4, s.c4.data(), ps);
    } else {
        // B1 starts again when g5 changes (and at the first block after a reset).
        if (!s.lastG5Valid) {
            s.lastG5 = g5;
            s.lastG5Valid = true;
        } else if (g5 != s.lastG5) {
            s.lastG5 = g5;
            s.bTime = 0;
            s.b1.clear();
        }

        s.accumulateFixed(s.c5.data(), s.b1, s.kernelPieces.data());

        // KERNEL as a stream is the file played once: partition bTime at block bTime.
        const bool playing = s.bTime < s.partitions;
        const float *base = playing ? s.kernelPieces.data() + s.bTime * ps : nullptr;
        float *b1 = s.b1.push(playing || g5 != 0.0f);
        if (playing)
            combine(b1, base, g5, s.c5.data(), ps);
        else if (g5 != 0.0f)
            scaleInto(b1, g5, s.c5.data(), ps);

        // The first P pieces of B1 are the kernel of CONV3.
        if (playing)
            std::copy(b1, b1 + ps, s.kernelWindow.data() + s.bTime * ps);
        ++s.bTime;

        s.accumulateFixed(s.c4.data(), s.w, s.kernelPieces.data());
        float *d = s.d.push(g4 != 0.0f);
        if (g4 != 0.0f)
            scaleInto(d, g4, s.c4.data(), ps);
    }

    // 5. CONV3(A2, B2) = WET. Its piece goes straight into the WET ring, after CONV2 and CONV4
    //    have used the ring.
    float *w = s.w.push(true);
    std::fill(w, w + ps, 0.0f);
    if (!stream)
        s.accumulateFixed(w, s.a2, s.kernelWindow.data());
    s.accumulateRolling(w, s.a2, s.d);

    // 6. The five inverse FFTs.
    s.emitOutput(s.c1.data(), s.tails[0], outputs[0]);
    s.emitOutput(s.c2.data(), s.tails[1], outputs[1]);
    s.emitOutput(w, s.tails[2], outputs[2]);
    s.emitOutput(s.c4.data(), s.tails[3], outputs[3]);
    s.emitOutput(s.c5.data(), s.tails[4], outputs[4]);

    // 7. A loop with too much gain grows without bound, and NaN or infinity would stay in it for
    //    ever. Clear everything and output silence instead. (A comparison with NaN is false, so
    //    this also catches NaN.)
    bool runaway = false;
    for (size_t k = 0; k < kNumOutputs && !runaway; ++k) {
        for (size_t i = 0; i < s.blockSize; ++i) {
            if (!(std::fabs(outputs[k][i]) <= kRunawayLimit)) {
                runaway = true;
                break;
            }
        }
    }
    if (runaway) {
        s.clearState();
        for (size_t k = 0; k < kNumOutputs; ++k)
            std::fill(outputs[k], outputs[k] + s.blockSize, 0.0f);
        ++m_runawayResets;
    }
}

void NetworkConvolutionEngine::reset() {
    if (m_impl)
        m_impl->clearState();
}

NetworkConvolutionEngine::KernelMode NetworkConvolutionEngine::getMode() const {
    return m_impl ? m_impl->mode : KernelMode::File;
}

size_t NetworkConvolutionEngine::getBlockSize() const {
    return m_impl ? m_impl->blockSize : 0;
}

size_t NetworkConvolutionEngine::getFftSize() const {
    return m_impl ? m_impl->fftSize : 0;
}

size_t NetworkConvolutionEngine::getNumPartitions() const {
    return m_impl ? m_impl->partitions : 0;
}

size_t NetworkConvolutionEngine::getKernelSize() const {
    return m_impl ? m_impl->kernelSize : 0;
}

} // namespace gyrus
