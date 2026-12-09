#include "gyrus/partitioning/UniformPartitioning.h"

#include <algorithm>
#include <stdexcept>

namespace gyrus {

namespace {

// Largest accepted block size (16M samples). Far above any real audio block, it only exists to
// keep the FFT size arithmetic from overflowing.
constexpr size_t kMaxBlockSize = size_t{1} << 24;

// Smallest FFT size used. KissFFT's real transform runs a complex FFT of half the length, so a
// size of 4 keeps that complex FFT on its fixed radix-2/4 butterflies, which never allocate.
constexpr size_t kMinFftSize = 4;

} // namespace

PartitionPlan UniformPartitioning::buildPlan(const PartitionConfig &config) {
    if (config.kernelSize == 0) {
        throw std::invalid_argument("Kernel size must be > 0");
    }
    if (config.blockSize == 0) {
        throw std::invalid_argument("Block size must be > 0");
    }
    if (config.blockSize > kMaxBlockSize) {
        throw std::invalid_argument("Block size is too large");
    }

    PartitionPlan plan;

    // Every partition is one block long, so each partition lines up with a block boundary.
    const size_t partitionSize = config.blockSize;

    // Convolving a block of blockSize samples with a partition of partitionSize samples gives
    // blockSize + partitionSize - 1 samples. The FFT must be at least that long, otherwise the
    // end of the result would wrap around onto its beginning.
    const size_t fftSize =
        std::max(kMinFftSize, nextPowerOf2(config.blockSize + partitionSize - 1));

    size_t currentPos = 0;

    while (currentPos < config.kernelSize) {
        const size_t endPos = std::min(currentPos + partitionSize, config.kernelSize);

        Partition partition;
        partition.startSample = currentPos;
        partition.endSample = endPos;
        partition.fftSize = fftSize;

        plan.addPartition(partition);

        currentPos = endPos;
    }

    return plan;
}

size_t UniformPartitioning::nextPowerOf2(size_t value) const {
    if (value == 0)
        return 1;
    size_t power = 1;
    while (power < value) {
        power <<= 1;
    }
    return power;
}

} // namespace gyrus
