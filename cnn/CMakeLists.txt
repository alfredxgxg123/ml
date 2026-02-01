cmake_minimum_required(VERSION 3.14)
project(CNNProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
    src/tensor.cpp
    src/layer.cpp
    src/conv_layer.cpp
    src/pooling_layer.cpp
    src/activation.cpp
    src/dense_layer.cpp
    src/cnn.cpp
)

add_library(cnn_core ${SOURCES})
target_include_directories(cnn_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_executable(cnn_demo src/main.cpp)
target_link_libraries(cnn_demo cnn_core)

if(BUILD_TESTS)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(cnn_tests
        tests/test_tensor.cpp
        tests/test_conv_layer.cpp
        tests/test_pooling_layer.cpp
        tests/test_activation.cpp
        tests/test_cnn.cpp
    )

    target_link_libraries(cnn_tests
        cnn_core
        gtest_main
        gmock_main
    )

    include(GoogleTest)
    gtest_discover_tests(cnn_tests)
endif()
