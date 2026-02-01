cmake_minimum_required(VERSION 3.14)
project(LSTMProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
    src/matrix.cpp
    src/lstm_cell.cpp
    src/lstm.cpp
)

add_library(lstm_core ${SOURCES})
target_include_directories(lstm_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_executable(lstm_demo src/main.cpp)
target_link_libraries(lstm_demo lstm_core)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(lstm_tests
        tests/test_matrix.cpp
        tests/test_lstm_cell.cpp
        tests/test_lstm.cpp
    )

    target_link_libraries(lstm_tests lstm_core gtest_main)
    include(GoogleTest)
    gtest_discover_tests(lstm_tests)
endif()
