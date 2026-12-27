CXX := g++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -pthread -Iinclude
LDFLAGS := -pthread

LIB_SRCS := src/packing.cpp src/kernels.cpp src/layers.cpp src/transformer.cpp src/model_io.cpp
LIB_OBJS := $(patsubst src/%.cpp,build/%.o,$(LIB_SRCS))
MAIN_OBJ := build/main.o
TEST_OBJ := build/test_bitnet.o

APP_BIN := build/bitnet
TEST_BIN := build/test_bitnet

.PHONY: all test clean

all: $(APP_BIN)

$(APP_BIN): $(LIB_OBJS) $(MAIN_OBJ)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

$(TEST_BIN): $(LIB_OBJS) $(TEST_OBJ)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

build/%.o: src/%.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c -o $@ $<

build/test_bitnet.o: tests/test_bitnet.cpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c -o $@ $<

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf build
