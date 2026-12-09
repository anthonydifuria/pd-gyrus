#include <catch2/catch_test_macros.hpp>

#include "gyrus/version.h"

TEST_CASE("Version string is valid", "[version]") {
    std::string ver = gyrus::version();

    REQUIRE_FALSE(ver.empty());
    REQUIRE(ver == "0.1.0");
}