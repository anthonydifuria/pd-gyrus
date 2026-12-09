#pragma once

#include <cstddef>

#include "gyrus/partitioning/PartitionStrategy.h"

namespace gyrus {

/**
 * @brief Uniform partitioning strategy.
 *
 * Divides the kernel into partitions that are all exactly one audio block long; only the last
 * one may be shorter. Making the partition length equal to the block size lines every partition
 * up with a block boundary, which is what lets the convolution engine sum the contribution of
 * all partitions in the frequency domain.
 *
 * Every partition gets the same FFT size: the smallest power of two that can hold the linear
 * convolution of one block with one partition (2 * blockSize - 1 samples), and at least 4.
 * Any block size is accepted; it does not have to be a power of two.
 *
 * PartitionConfig::sampleRate and PartitionConfig::maxPartitions are currently ignored.
 *
 * Example:
 *   kernelSize = 20000, blockSize = 512
 *   partitions: 39 x 512 samples and 1 x 32 samples, all with fftSize = 1024
 */
class UniformPartitioning : public PartitionStrategy {
  public:
    /**
     * @brief Build the plan for the given configuration.
     * @throws std::invalid_argument if the kernel size or the block size is zero, or if the
     *         block size is unreasonably large.
     */
    PartitionPlan buildPlan(const PartitionConfig &config) override;

    /** @brief Name of the strategy, used for logging and debugging. */
    const char *name() const override { return "UniformPartitioning"; }

  private:
    /** @brief Compute the smallest power of 2 >= value (1 for a value of 0). */
    size_t nextPowerOf2(size_t value) const;
};

} // namespace gyrus
