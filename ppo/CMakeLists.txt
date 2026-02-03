cmake_minimum_required(VERSION 3.14)
project(PPOProject VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BUILD_TESTS "Build tests" ON)

include_directories(${PROJECT_SOURCE_DIR}/include)

set(SOURCES
    src/policy_network.cpp
    src/value_network.cpp
    src/ppo_agent.cpp
    src/trajectory_buffer.cpp
    src/gae.cpp
)

add_library(ppo_core ${SOURCES})
target_include_directories(ppo_core PUBLIC ${PROJECT_SOURCE_DIR}/include)

add_executable(ppo_demo src/main.cpp)
target_link_libraries(ppo_demo ppo_core)

if(BUILD_TESTS)
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG release-1.12.1
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(ppo_tests
        tests/test_policy_network.cpp
        tests/test_value_network.cpp
        tests/test_gae.cpp
        tests/test_ppo_agent.cpp
    )

    target_link_libraries(ppo_tests ppo_core gtest_main)
    include(GoogleTest)
    gtest_discover_tests(ppo_tests)
endif()
