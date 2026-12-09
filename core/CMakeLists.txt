add_library(gyrus_core STATIC
    src/version.cpp
    src/convolution/OverlapAddConvolutionEngine.cpp
    src/convolution/CascadeConvolutionEngine.cpp
    src/convolution/NetworkConvolutionEngine.cpp
    src/fft/KissFFTWrapper.cpp
    src/io/WavReader.cpp
    src/kernel/KernelUtils.cpp
    src/kernel/Resampler.cpp
    src/partitioning/PartitionPlan.cpp
    src/partitioning/UniformPartitioning.cpp
)

# The core is linked into the Pure Data external (a shared module), so it must be
# position-independent.
set_target_properties(gyrus_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(gyrus_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# KissFFT is an implementation detail of the core and is linked statically.
target_link_libraries(gyrus_core PRIVATE kissfft)
