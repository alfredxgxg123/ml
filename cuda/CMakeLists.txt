cmake_minimum_required(VERSION 3.18)
project(CUDAProject LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75)  # Adjust for your GPU

find_package(CUDAToolkit REQUIRED)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

# CUDA sources
set(CUDA_SOURCES
    src/vector_ops.cu
    src/matrix_ops.cu
    src/conv_ops.cu
    src/reduction_ops.cu
    src/memory_utils.cu
)

# Regular C++ sources
set(CPP_SOURCES
    src/cuda_utils.cpp
)

# CUDA library
add_library(cuda_core ${CUDA_SOURCES} ${CPP_SOURCES})
target_link_libraries(cuda_core CUDA::cudart)

# Demo executable
add_executable(cuda_demo src/main.cu)
target_link_libraries(cuda_demo cuda_core CUDA::cudart)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(cuda_tests
        tests/test_vector_ops.cu
        tests/test_matrix_ops.cu
        tests/test_memory.cu
    )

    target_link_libraries(cuda_tests cuda_core gtest_main CUDA::cudart)
    include(GoogleTest)
    gtest_discover_tests(cuda_tests)
endif()
