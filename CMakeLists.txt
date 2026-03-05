cmake_minimum_required(VERSION 3.20)
project(MatmulGLSL LANGUAGES CXX)

# ─────────────────────────────────────────────────────────────────────────────
# Cross-compilation notes
# ─────────────────────────────────────────────────────────────────────────────
# Native build (current machine is also the target):
#   cmake -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#
# Cross-compile to AArch64 (when toolchains/ directory is added later):
#   cmake -B build-arm64 \
#         -DCMAKE_TOOLCHAIN_FILE=toolchains/aarch64-linux-gnu.cmake \
#         -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-arm64
#
# The toolchain file is expected to set:
#   CMAKE_SYSTEM_NAME       = Linux
#   CMAKE_SYSTEM_PROCESSOR  = aarch64         ← drives arch detection below
#   CMAKE_C_COMPILER        = aarch64-linux-gnu-gcc
#   CMAKE_CXX_COMPILER      = aarch64-linux-gnu-g++
#   CMAKE_SYSROOT           = /path/to/sysroot (optional but recommended)
#
# Vulkan when cross-compiling:
#   The Vulkan headers are architecture-neutral; only the loader .so differs.
#   Point CMake at the cross-sysroot's Vulkan install:
#     -DVulkan_INCLUDE_DIR=<sysroot>/usr/include
#     -DVulkan_LIBRARY=<sysroot>/usr/lib/aarch64-linux-gnu/libvulkan.so
#
# glslangValidator always runs on the BUILD HOST (SPIR-V is arch-neutral).
# ─────────────────────────────────────────────────────────────────────────────

# ─── C++ standard ─────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release if the user did not specify a build type.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
message(STATUS "Build type : ${CMAKE_BUILD_TYPE}")

# ─── Architecture detection ────────────────────────────────────────────────────
# CMAKE_SYSTEM_PROCESSOR is set by the toolchain file when cross-compiling,
# or auto-detected from the host when building natively.
# Override on the command line if needed: -DTARGET_ARCH=arm64
if(NOT DEFINED TARGET_ARCH)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        set(TARGET_ARCH "arm64")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(armv7.*|armhf|arm)$")
        set(TARGET_ARCH "arm32")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set(TARGET_ARCH "x86_64")
    else()
        message(WARNING
            "Unrecognised CMAKE_SYSTEM_PROCESSOR='${CMAKE_SYSTEM_PROCESSOR}'. "
            "Defaulting to x86_64.  Pass -DTARGET_ARCH=<arch> to override.")
        set(TARGET_ARCH "x86_64")
    endif()
endif()
message(STATUS "Target arch : ${TARGET_ARCH}")

# ─── Architecture-specific compiler flags ─────────────────────────────────────
# Each block also reserves a commented section for SoC/micro-arch tuning that
# can be uncommented when targeting specific silicon.
if(TARGET_ARCH STREQUAL "x86_64")
    # Baseline x86-64 (SSE2 always available).
    # Uncomment the line that matches your CPU generation:
    #   x86-64-v2 → Nehalem+  (SSE4.2, POPCNT)
    #   x86-64-v3 → Haswell+  (AVX2, FMA, BMI2)  ← common for modern desktops/servers
    #   x86-64-v4 → Skylake-X (AVX-512)
    add_compile_options(
        -march=x86-64          # safe baseline for any x86-64 chip
        # -march=x86-64-v3     # uncomment for Haswell+ / Zen 2+ with AVX2
        # -march=native        # uncomment to auto-detect the BUILD machine's ISA
    )

elseif(TARGET_ARCH STREQUAL "arm64")
    # Baseline ARMv8-A (NEON/FP always present in AArch64).
    # Uncomment to target a specific micro-architecture:
    add_compile_options(
        -march=armv8-a
        # -mcpu=cortex-a55      # efficiency core (e.g. Raspberry Pi 5, mobile)
        # -mcpu=cortex-a78      # performance core (e.g. Snapdragon 888)
        # -mcpu=cortex-x1       # big core
        # -march=armv8.2-a+fp16 # enable native fp16 arithmetic (ARMv8.2+)
    )

elseif(TARGET_ARCH STREQUAL "arm32")
    # ARMv7-A with NEON and hard-float ABI.
    add_compile_options(
        -march=armv7-a
        -mfpu=neon-fp-armv8
        -mfloat-abi=hard
        # -mcpu=cortex-a15      # uncomment for specific ARM32 SoC
    )
endif()

# ─── Vulkan ───────────────────────────────────────────────────────────────────
# Respects the VULKAN_SDK environment variable set by LunarG's setup-env.sh,
# and accepts manual overrides via -DVulkan_INCLUDE_DIR / -DVulkan_LIBRARY.
find_package(Vulkan REQUIRED)
message(STATUS "Vulkan include : ${Vulkan_INCLUDE_DIRS}")
message(STATUS "Vulkan library : ${Vulkan_LIBRARIES}")

# ─── Shader compilation (GLSL → SPIR-V) ───────────────────────────────────────
# glslangValidator runs on the BUILD HOST.  SPIR-V output is architecture-
# neutral, so one compilation pass serves both native and cross-compile targets.
find_program(GLSLANG_VALIDATOR
    NAMES glslangValidator glslang-validator glslang
    HINTS
        ENV VULKAN_SDK              # LunarG SDK layout: $VULKAN_SDK/bin/glslangValidator
        $ENV{VULKAN_SDK}/bin
        /usr/bin
        /usr/local/bin
    REQUIRED)
message(STATUS "glslangValidator : ${GLSLANG_VALIDATOR}")

set(SHADER_SRC_DIR ${CMAKE_SOURCE_DIR}/Shaders)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/Shaders)
file(MAKE_DIRECTORY ${SHADER_OUT_DIR})

# List of shaders to compile (relative to SHADER_SRC_DIR).
set(SHADER_SOURCES
    matmul.vert
    matmul.frag
    matmul_naive.frag
    matmul_vectorize.frag
    matmul_fusion.frag
    matmul_coop_load.frag
)

set(SHADER_SPV_FILES "")
foreach(SHADER IN LISTS SHADER_SOURCES)
    set(SRC "${SHADER_SRC_DIR}/${SHADER}")
    set(SPV "${SHADER_OUT_DIR}/${SHADER}.spv")

    add_custom_command(
        OUTPUT  "${SPV}"
        COMMAND "${GLSLANG_VALIDATOR}"
                --target-env vulkan1.2   # match VK_API_VERSION_1_2 in the driver
                -V "${SRC}"
                -o "${SPV}"
        DEPENDS "${SRC}"
        COMMENT "Compiling shader  ${SHADER}  →  ${SHADER}.spv"
        VERBATIM
    )
    list(APPEND SHADER_SPV_FILES "${SPV}")
endforeach()

# A named target so you can also run:  cmake --build build --target shaders
add_custom_target(shaders ALL DEPENDS ${SHADER_SPV_FILES})

# ─── Driver executable ─────────────────────────────────────────────────────────
add_executable(matmul_driver
    Drivers/Vulkan_driver.cpp
)

target_link_libraries(matmul_driver PRIVATE Vulkan::Vulkan)

# matmul_driver must not link before the SPIR-V files exist.
add_dependencies(matmul_driver shaders)

# Copy compiled SPIR-V files next to the executable so the driver can load
# them with the relative path  "Shaders/<name>.spv".
add_custom_command(TARGET matmul_driver POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${SHADER_OUT_DIR}"
            "$<TARGET_FILE_DIR:matmul_driver>/Shaders"
    COMMENT "Copying SPIR-V binaries → $<TARGET_FILE_DIR:matmul_driver>/Shaders/"
)

message(STATUS
    "──────────────────────────────────────────────────────\n"
    "  To build:  cmake --build <build-dir>\n"
    "  To run:    ./<build-dir>/matmul_driver\n"
    "──────────────────────────────────────────────────────")
