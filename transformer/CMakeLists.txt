cmake_minimum_required(VERSION 3.14)
project(TransformerProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
    src/matrix.cpp
    src/attention.cpp
    src/multi_head_attention.cpp
    src/feed_forward.cpp
    src/positional_encoding.cpp
    src/transformer_block.cpp
    src/transformer.cpp
)

add_library(transformer_core ${SOURCES})
target_include_directories(transformer_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_executable(transformer_demo src/main.cpp)
target_link_libraries(transformer_demo transformer_core)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(transformer_tests
        tests/test_matrix.cpp
        tests/test_attention.cpp
        tests/test_multi_head_attention.cpp
        tests/test_positional_encoding.cpp
        tests/test_transformer.cpp
    )

    target_link_libraries(transformer_tests transformer_core gtest_main)
    include(GoogleTest)
    gtest_discover_tests(transformer_tests)
endif()
