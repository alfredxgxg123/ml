cmake_minimum_required(VERSION 3.14)
project(RLProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Options
option(BUILD_TESTS "Build tests" ON)

# Include directories
include_directories(${PROJECT_SOURCE_DIR}/include)

# Source files
set(SOURCES
    src/environment.cpp
    src/agent.cpp
    src/q_learning_agent.cpp
    src/grid_world.cpp
)

# Create library
add_library(rl_core ${SOURCES})
target_include_directories(rl_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

# Main executable (optional demo)
add_executable(rl_demo src/main.cpp)
target_link_libraries(rl_demo rl_core)

# Tests
if(BUILD_TESTS)
    enable_testing()

    # Google Test
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(rl_tests
        tests/test_environment.cpp
        tests/test_agent.cpp
        tests/test_q_learning.cpp
        tests/test_grid_world.cpp
    )

    target_link_libraries(rl_tests
        rl_core
        gtest_main
        gmock_main
    )

    include(GoogleTest)
    gtest_discover_tests(rl_tests)
endif()
