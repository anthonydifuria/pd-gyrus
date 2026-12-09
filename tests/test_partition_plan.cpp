#include <catch2/catch_test_macros.hpp>

#include "gyrus/partitioning/PartitionPlan.h"

TEST_CASE("PartitionPlan validation", "[partitioning]") {
    gyrus::PartitionPlan plan;

    SECTION("Empty plan is valid only for empty kernel") {
        REQUIRE(plan.validate(0));
        REQUIRE_FALSE(plan.validate(100));
    }

    SECTION("Valid plan covering entire kernel") {
        plan.addPartition({0, 256, 512});
        plan.addPartition({256, 512, 512});
        plan.addPartition({512, 1024, 1024});

        REQUIRE(plan.validate(1024));
        REQUIRE(plan.numPartitions() == 3);
    }

    SECTION("Invalid plan with gap") {
        plan.addPartition({0, 256, 512});
        plan.addPartition({512, 1024, 1024}); // gap between 256 and 512

        REQUIRE_FALSE(plan.validate(1024));
    }

    SECTION("Invalid plan not starting at 0") {
        plan.addPartition({10, 256, 512});
        plan.addPartition({256, 1024, 1024});

        REQUIRE_FALSE(plan.validate(1024));
    }

    SECTION("Invalid plan not ending at kernelSize") {
        plan.addPartition({0, 256, 512});
        plan.addPartition({256, 512, 512});

        REQUIRE_FALSE(plan.validate(1024));
    }

    SECTION("Invalid plan with zero-length partition") {
        plan.addPartition({0, 256, 512});
        plan.addPartition({256, 256, 512}); // zero length
        plan.addPartition({256, 1024, 1024});

        REQUIRE_FALSE(plan.validate(1024));
    }
}