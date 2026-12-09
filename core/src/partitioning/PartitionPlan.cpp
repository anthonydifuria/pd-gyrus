#include "gyrus/partitioning/PartitionPlan.h"

namespace gyrus {

bool PartitionPlan::validate(size_t kernelSize) const {
    if (m_partitions.empty()) {
        return kernelSize == 0;
    }

    // First partition must start at 0
    if (m_partitions.front().startSample != 0) {
        return false;
    }

    // Last partition must end at kernelSize
    if (m_partitions.back().endSample != kernelSize) {
        return false;
    }

    // Partitions must be contiguous: end of partition[i] == start of partition[i+1]
    for (size_t i = 1; i < m_partitions.size(); ++i) {
        if (m_partitions[i].startSample != m_partitions[i - 1].endSample) {
            return false;
        }
        // Each partition must have positive length
        if (m_partitions[i].startSample >= m_partitions[i].endSample) {
            return false;
        }
    }

    // First partition must also have positive length
    if (m_partitions.front().startSample >= m_partitions.front().endSample) {
        return false;
    }

    return true;
}

} // namespace gyrus