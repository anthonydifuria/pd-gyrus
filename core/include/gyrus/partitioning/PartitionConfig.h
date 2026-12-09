#pragma once

#include <cstddef>

namespace gyrus {

/**
 * @brief Configuration for partition planning.
 *
 * Contains all the parameters needed by a PartitionStrategy to compute
 * a partitioning plan for a given kernel.
 */
struct PartitionConfig {
    size_t kernelSize;    ///< Total number of samples in the kernel
    size_t blockSize;     ///< Audio block size (e.g., 64, 128, 256, 512)
    size_t sampleRate;    ///< Sample rate in Hz
    size_t maxPartitions; ///< Maximum number of partitions (0 = unlimited)
};

} // namespace gyrus