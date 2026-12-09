cmake_minimum_required(VERSION 3.15)
project(Gyrus VERSION 0.1.0 LANGUAGES CXX)

# C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build every target as position-independent code. The Pure Data external is a shared module
# that links the static core and KissFFT libraries, which requires position-independent objects.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Default to an optimized build. Without a build type, single-configuration generators
# (Makefiles, Ninja) compile with no optimization flags at all, which is far too slow for
# real-time convolution. Pass -DCMAKE_BUILD_TYPE=Debug when you need to debug.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Third-party dependencies are downloaded at configure time.
include(FetchContent)

# Catch2: unit-test framework
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.4.0 # Stable release
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(Catch2)

# KissFFT: FFT backend of the DSP core
FetchContent_Declare(
    kissfft
    GIT_REPOSITORY https://github.com/mborgerding/kissfft.git
    GIT_TAG        131.1.0 # Latest stable tag
    GIT_SHALLOW    TRUE
)

# KissFFT options: skip tests, tools and pkg-config files, and build a static library so that
# the Pure Data external is self-contained (no libkissfft shared object to ship next to it).
set(KISSFFT_TEST OFF CACHE BOOL "" FORCE)
set(KISSFFT_TOOLS OFF CACHE BOOL "" FORCE)
set(KISSFFT_OPENMP OFF CACHE BOOL "" FORCE)
set(KISSFFT_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(KISSFFT_STATIC ON CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(kissfft)

# Core library
add_subdirectory(core)

# Tests
enable_testing()
add_subdirectory(tests)

# Pure Data externals
add_subdirectory(externals/puredata)
