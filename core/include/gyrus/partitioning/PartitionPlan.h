#pragma once

#include <cstddef>
#include <vector>

namespace gyrus {

/**
 * @brief A single partition within a partitioning plan.
 *
 * Each partition represents a contiguous segment of the kernel
 * that will be processed with a specific FFT size.
 */
struct Partition {
    size_t startSample; ///< Start index in the kernel (inclusive)
    size_t endSample;   ///< End index in the kernel (exclusive)
    size_t fftSize;     ///< FFT size to use for this partition

    size_t length() const { return endSample - startSample; }
};

/**
 * @brief Complete partitioning plan for a kernel.
 *
 * Contains the ordered list of partitions that cover the entire kernel
 * without gaps or overlaps. The plan is computed by a PartitionStrategy
 * and consumed by the ConvolutionEngine.
 */
class PartitionPlan {
  public:
    PartitionPlan() = default;

    void addPartition(const Partition &partition) { m_partitions.push_back(partition); }

    const std::vector<Partition> &partitions() const { return m_partitions; }

    size_t numPartitions() const { return m_partitions.size(); }

    bool empty() const { return m_partitions.empty(); }

    /**
     * @brief Validate that the plan covers the entire kernel without gaps or overlaps.
     * @param kernelSize Expected total kernel size.
     * @return true if the plan is valid.
     */
    bool validate(size_t kernelSize) const;

  private:
    std::vector<Partition> m_partitions;
};

} // namespace gyrus