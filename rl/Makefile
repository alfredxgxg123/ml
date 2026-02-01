# Simple Makefile for RL Project
# Alternative to CMake for quick builds

CXX = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -I./include
LDFLAGS =

# Directories
SRC_DIR = src
TEST_DIR = tests
BUILD_DIR = build
BIN_DIR = bin

# Source files
SOURCES = $(SRC_DIR)/environment.cpp \
          $(SRC_DIR)/agent.cpp \
          $(SRC_DIR)/q_learning_agent.cpp \
          $(SRC_DIR)/grid_world.cpp

# Object files
OBJECTS = $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(SOURCES))

# Test files
TEST_SOURCES = $(TEST_DIR)/test_environment.cpp \
               $(TEST_DIR)/test_agent.cpp \
               $(TEST_DIR)/test_q_learning.cpp \
               $(TEST_DIR)/test_grid_world.cpp

# Executables
DEMO = $(BIN_DIR)/rl_demo
TESTS = $(BIN_DIR)/rl_tests

.PHONY: all clean demo tests run-demo run-tests dirs

all: dirs demo

dirs:
	@mkdir -p $(BUILD_DIR) $(BIN_DIR)

# Build library objects
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Build demo
demo: dirs $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) $(SRC_DIR)/main.cpp -o $(DEMO) $(LDFLAGS)
	@echo "Demo built: $(DEMO)"

# Build tests (requires Google Test)
# Note: This requires Google Test to be installed
# On macOS: brew install googletest
# On Ubuntu: sudo apt-get install libgtest-dev
tests: dirs $(OBJECTS)
	@if ! pkg-config --exists gtest 2>/dev/null; then \
		echo "Error: Google Test not found. Install it first:"; \
		echo "  macOS: brew install googletest"; \
		echo "  Ubuntu: sudo apt-get install libgtest-dev"; \
		echo "  Or use CMake build which downloads it automatically."; \
		exit 1; \
	fi
	$(CXX) $(CXXFLAGS) $(OBJECTS) $(TEST_SOURCES) -o $(TESTS) \
		$(shell pkg-config --cflags --libs gtest gtest_main) -pthread
	@echo "Tests built: $(TESTS)"

run-demo: demo
	./$(DEMO)

run-tests: tests
	./$(TESTS)

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

help:
	@echo "RL Project Makefile"
	@echo ""
	@echo "Targets:"
	@echo "  make           - Build demo (default)"
	@echo "  make demo      - Build demo executable"
	@echo "  make tests     - Build tests (requires Google Test)"
	@echo "  make run-demo  - Build and run demo"
	@echo "  make run-tests - Build and run tests"
	@echo "  make clean     - Remove build artifacts"
	@echo ""
	@echo "Note: For tests, you can also use CMake which auto-downloads Google Test:"
	@echo "  mkdir build && cd build && cmake .. && make && ./rl_tests"
