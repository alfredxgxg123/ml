cmake_minimum_required(VERSION 3.14)
project(RNNProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
    src/matrix.cpp
    src/rnn_cell.cpp
    src/rnn.cpp
)

add_library(rnn_core ${SOURCES})
target_include_directories(rnn_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_executable(rnn_demo src/main.cpp)
target_link_libraries(rnn_demo rnn_core)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(rnn_tests
        tests/test_matrix.cpp
        tests/test_rnn_cell.cpp
        tests/test_rnn.cpp
    )

    target_link_libraries(rnn_tests rnn_core gtest_main)
    include(GoogleTest)
    gtest_discover_tests(rnn_tests)
endif()
