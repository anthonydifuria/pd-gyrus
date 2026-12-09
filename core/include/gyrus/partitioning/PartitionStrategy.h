#pragma once

#include "gyrus/partitioning/PartitionConfig.h"
#include "gyrus/partitioning/PartitionPlan.h"

namespace gyrus {

/**
 * @brief Abstract interface for partitioning strategies.
 *
 * A PartitionStrategy computes a PartitionPlan that describes how to
 * divide a kernel into partitions for FFT-based convolution.
 *
 * Different implementations can use different heuristics:
 * - UniformPartitioning: all partitions have the same size
 * - ProgressivePartitioning: partitions grow progressively
 * - AdaptivePartitioning: partitions adapt to CPU budget
 *
 * Implementations must be deterministic: the same config must always
 * produce the same plan.
 */
class PartitionStrategy {
  public:
    virtual ~PartitionStrategy() = default;

    /**
     * @brief Compute a partitioning plan for the given configuration.
     * @param config Partitioning parameters.
     * @return A complete PartitionPlan covering the entire kernel.
     * @throws std::invalid_argument if the configuration is invalid.
     */
    virtual PartitionPlan buildPlan(const PartitionConfig &config) = 0;

    /**
     * @brief Human-readable name of the strategy (for logging/debugging).
     */
    virtual const char *name() const = 0;
};

} // namespace gyrus