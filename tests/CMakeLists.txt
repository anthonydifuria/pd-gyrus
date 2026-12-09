add_executable(gyrus_tests
    test_version.cpp
    test_fft.cpp
    test_kernel_utils.cpp
    test_partition_plan.cpp
    test_uniform_partitioning.cpp
    test_convolution_engine.cpp
    test_convolution_accuracy.cpp
    test_convolution_contract.cpp
    test_cascade_convolution.cpp
    test_network_convolution.cpp
    test_wav_reader.cpp
    test_resampler.cpp
)

target_link_libraries(gyrus_tests PRIVATE
    gyrus_core
    Catch2::Catch2WithMain
)

include(CTest)
include(Catch)
catch_discover_tests(gyrus_tests)