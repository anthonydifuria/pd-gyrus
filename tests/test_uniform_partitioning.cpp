#include <catch2/catch_test_macros.hpp>

#include "gyrus/partitioning/UniformPartitioning.h"

TEST_CASE("UniformPartitioning basic functionality", "[partitioning]") {
    gyrus::UniformPartitioning strategy;

    SECTION("Simple case: kernelSize=32768, blockSize=512") {
        gyrus::PartitionConfig config;
        config.kernelSize = 32768;
        config.blockSize = 512;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        gyrus::PartitionPlan plan = strategy.buildPlan(config);

        // partitionSize = 512
        // 32768 / 512 = 64 partitions
        REQUIRE(plan.numPartitions() == 64);
        REQUIRE(plan.validate(config.kernelSize));

        for (const auto &partition : plan.partitions()) {
            REQUIRE(partition.length() == 512);
            // 512 (block) + 512 (partition) - 1 = 1023 -> next power of 2 is 1024
            REQUIRE(partition.fftSize == 1024);
        }
    }

    SECTION("Kernel not divisible by partition size") {
        gyrus::PartitionConfig config;
        config.kernelSize = 20000;
        config.blockSize = 512;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        gyrus::PartitionPlan plan = strategy.buildPlan(config);

        // partitionSize = 512
        // 20000 / 512 = 39.0625 -> 39 partitions of 512 samples + 1 of 32 samples
        REQUIRE(plan.numPartitions() == 40);
        REQUIRE(plan.validate(config.kernelSize));

        // First 39 partitions: 512 each
        for (size_t i = 0; i < 39; ++i) {
            REQUIRE(plan.partitions()[i].length() == 512);
            REQUIRE(plan.partitions()[i].fftSize == 1024); // 512 + 512 - 1 = 1023 -> 1024
        }
        // Last partition: 20000 - (39 * 512) = 32
        REQUIRE(plan.partitions()[39].length() == 32);
        REQUIRE(plan.partitions()[39].fftSize == 1024);
    }

    SECTION("Small kernel") {
        gyrus::PartitionConfig config;
        config.kernelSize = 1000;
        config.blockSize = 512;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        gyrus::PartitionPlan plan = strategy.buildPlan(config);

        // partitionSize = 512
        // 1000 / 512 = 1.95 -> 2 partitions
        REQUIRE(plan.numPartitions() == 2);
        REQUIRE(plan.validate(config.kernelSize));

        REQUIRE(plan.partitions()[0].length() == 512);
        REQUIRE(plan.partitions()[0].fftSize == 1024);

        REQUIRE(plan.partitions()[1].length() == 488);
        REQUIRE(plan.partitions()[1].fftSize == 1024);
    }

    SECTION("Block size not power of 2") {
        gyrus::PartitionConfig config;
        config.kernelSize = 10000;
        config.blockSize = 600; // Not power of 2
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        gyrus::PartitionPlan plan = strategy.buildPlan(config);

        REQUIRE(plan.validate(config.kernelSize));

        // The partition size is the block size itself (600), so that every partition lines up
        // with a block boundary: 10000 / 600 = 16.67 -> 16 partitions of 600 and one of 400.
        REQUIRE(plan.numPartitions() == 17);
        for (size_t i = 0; i < 16; ++i) {
            REQUIRE(plan.partitions()[i].length() == 600);
        }
        REQUIRE(plan.partitions()[16].length() == 400);

        for (const auto &partition : plan.partitions()) {
            // 600 (block) + 600 (partition) - 1 = 1199 -> next power of 2 is 2048
            REQUIRE(partition.fftSize == 2048);
        }
    }

    SECTION("Invalid config: zero kernel size") {
        gyrus::PartitionConfig config;
        config.kernelSize = 0;
        config.blockSize = 512;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        REQUIRE_THROWS_AS(strategy.buildPlan(config), std::invalid_argument);
    }

    SECTION("Invalid config: zero block size") {
        gyrus::PartitionConfig config;
        config.kernelSize = 10000;
        config.blockSize = 0;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        REQUIRE_THROWS_AS(strategy.buildPlan(config), std::invalid_argument);
    }
}

TEST_CASE("UniformPartitioning plans suit the convolution engine", "[partitioning]") {
    gyrus::UniformPartitioning strategy;

    // Includes tiny blocks, powers of two and sizes that are not powers of two.
    const size_t blockSizes[] = {1, 2, 3, 7, 64, 100, 441, 512, 1000, 4096};

    for (size_t blockSize : blockSizes) {
        INFO("blockSize = " << blockSize);

        gyrus::PartitionConfig config;
        config.kernelSize = 10 * blockSize + 1; // ten full partitions and a one-sample remainder
        config.blockSize = blockSize;
        config.sampleRate = 48000;
        config.maxPartitions = 0;

        const gyrus::PartitionPlan plan = strategy.buildPlan(config);
        REQUIRE(plan.validate(config.kernelSize));
        REQUIRE(plan.numPartitions() == 11);

        // The smallest power of two that holds a block convolved with a partition, and at
        // least 4: computed here with a plain loop, independently of the implementation.
        size_t expectedFftSize = 4;
        while (expectedFftSize < 2 * blockSize - 1) {
            expectedFftSize <<= 1;
        }

        for (size_t p = 0; p < plan.numPartitions(); ++p) {
            const auto &partition = plan.partitions()[p];
            // Partition p starts p blocks into the kernel and is one block long (the last
            // partition holds the one-sample remainder).
            REQUIRE(partition.startSample == p * blockSize);
            REQUIRE(partition.length() == (p < 10 ? blockSize : 1));
            REQUIRE(partition.fftSize == expectedFftSize);
        }
    }
}

TEST_CASE("UniformPartitioning rejects unreasonably large block sizes", "[partitioning]") {
    gyrus::UniformPartitioning strategy;

    gyrus::PartitionConfig config;
    config.kernelSize = 10;
    config.sampleRate = 48000;
    config.maxPartitions = 0;

    // 16M samples is the largest accepted block size.
    config.blockSize = size_t{1} << 24;
    REQUIRE_NOTHROW(strategy.buildPlan(config));

    config.blockSize = (size_t{1} << 24) + 1;
    REQUIRE_THROWS_AS(strategy.buildPlan(config), std::invalid_argument);
}

TEST_CASE("UniformPartitioning strategy name", "[partitioning]") {
    gyrus::UniformPartitioning strategy;
    REQUIRE(std::string(strategy.name()) == "UniformPartitioning");
}