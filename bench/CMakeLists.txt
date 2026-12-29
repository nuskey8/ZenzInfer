cmake_minimum_required(VERSION 3.16)
project(zenz_gbench LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# Google Benchmark
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1
    GIT_SHALLOW TRUE
)

# azooKey/llama.cpp (feat/zenz-hc4-gguf: supports both zenz v3.2 GPT-2 and v3.5 HC4/Engram)
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    azookey_llama
    URL https://codeload.github.com/azooKey/llama.cpp/tar.gz/1d50055985c521dde0d784f042b8fbc5fcd6958e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(googlebenchmark azookey_llama)

get_filename_component(ZENZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ZENZ_LIB "${CMAKE_CURRENT_BINARY_DIR}/libzenzinfer${CMAKE_STATIC_LIBRARY_SUFFIX}")

set(ZENZ_CPU_FLAGS "")
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    set(ZENZ_CPU_FLAGS "-mcpu=generic+dotprod+fullfp16+lse")
endif()

add_custom_command(
    OUTPUT "${ZENZ_LIB}"
    COMMAND zig build-lib -OReleaseFast -fllvm -lc ${ZENZ_CPU_FLAGS}
        --dep zenzinfer
        -Mroot=${ZENZ_ROOT}/src/c.zig
        -Mzenzinfer=${ZENZ_ROOT}/src/root.zig
        -femit-bin=${ZENZ_LIB}
    DEPENDS
        "${ZENZ_ROOT}/src/c.zig"
        "${ZENZ_ROOT}/src/root.zig"
        "${ZENZ_ROOT}/src/gguf.zig"
        "${ZENZ_ROOT}/src/runtime.zig"
        "${ZENZ_ROOT}/src/gpt2.zig"
        "${ZENZ_ROOT}/src/hc4.zig"
        "${ZENZ_ROOT}/src/model.zig"
        "${ZENZ_ROOT}/src/kernels.zig"
        "${ZENZ_ROOT}/src/inference.zig"
        "${ZENZ_ROOT}/src/session.zig"
    COMMENT "Building ZenzInfer C API static library"
)

add_custom_target(zenzinfer_static DEPENDS "${ZENZ_LIB}")

add_executable(zenz-gbench
    main.cpp
    zenz_engine.cpp
    llama_engine.cpp
)
add_dependencies(zenz-gbench zenzinfer_static)
target_include_directories(zenz-gbench PRIVATE "${ZENZ_ROOT}/include")
target_link_libraries(zenz-gbench PRIVATE
    "${ZENZ_LIB}"
    llama
    benchmark::benchmark
)
