# Pure Data external configuration

# The Pure Data headers (m_pd.h) are downloaded at configure time, so no local Pd installation
# is needed to build the external.
include(FetchContent)
FetchContent_Declare(
    puredata_headers
    GIT_REPOSITORY https://github.com/pure-data/pure-data.git
    GIT_TAG        0.54-1
    GIT_SHALLOW    TRUE
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
)
FetchContent_MakeAvailable(puredata_headers)

# Apply to one external every setting that the externals share: output name, file suffix of
# the platform, Pure Data headers, the core library and the platform-specific linker flags.
function(gyrus_configure_external target output_name)
    # Set output name (without lib prefix on Unix)
    set_target_properties(${target} PROPERTIES
        PREFIX ""
        OUTPUT_NAME "${output_name}"
    )

    # Platform-specific extensions
    if(APPLE)
        set_target_properties(${target} PROPERTIES SUFFIX ".pd_darwin")
    elseif(WIN32)
        set_target_properties(${target} PROPERTIES SUFFIX ".dll")
    else()
        set_target_properties(${target} PROPERTIES SUFFIX ".pd_linux")
    endif()

    # Include Pure Data headers
    target_include_directories(${target} PRIVATE
        ${puredata_headers_SOURCE_DIR}/src
    )

    # Link against our core library (KissFFT is linked statically into it)
    target_link_libraries(${target} PRIVATE gyrus_core)

    # Pure Data externals need position-independent code
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )

    # Platform-specific linker flags for unresolved symbols
    if(APPLE)
        # macOS: allow unresolved symbols (resolved at runtime by Pd)
        set_target_properties(${target} PROPERTIES
            LINK_FLAGS "-undefined dynamic_lookup"
        )
    elseif(WIN32)
        # Windows: allow unresolved symbols.
        # NOTE: this only gets the DLL to link. A DLL that actually loads in Pd on Windows has to be
        # linked against Pd's import library (pd.lib), which is not available from the headers
        # downloaded above. This is not verified yet.
        set_target_properties(${target} PROPERTIES
            LINK_FLAGS "/FORCE:UNRESOLVED"
        )
    else()
        # Linux: MODULE libraries already allow unresolved symbols
        # No special flags needed
    endif()

    # Suppress some warnings for Pure Data compatibility
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wno-write-strings)
    endif()
endfunction()

# gyrus.conv~: convolution with one kernel
add_library(gyrus_conv MODULE
    gyrus_conv.cpp
)
gyrus_configure_external(gyrus_conv "gyrus.conv~")

# gyrus.conv2~: convolution with two kernels in series, computed inside one FFT
add_library(gyrus_conv2 MODULE
    gyrus_conv2.cpp
)
gyrus_configure_external(gyrus_conv2 "gyrus.conv2~")

# gyrus.cnet~: network of five convolutions with feedback, computed in the frequency domain
add_library(gyrus_cnet MODULE
    gyrus_cnet.cpp
)
gyrus_configure_external(gyrus_cnet "gyrus.cnet~")
