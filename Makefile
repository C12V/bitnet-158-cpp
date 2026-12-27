CXX := g++
HAS_AVX2 := $(shell grep -m1 -qw avx2 /proc/cpuinfo 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_AVX2),1)
AVX_FLAGS ?= -mavx2
else
AVX_FLAGS ?=
endif
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -pthread $(AVX_FLAGS) -Iinclude
LDFLAGS := -pthread

LIB_SRCS := src/packing.cpp src/kernels.cpp src/layers.cpp src/transformer.cpp src/model_io.cpp src/trainer.cpp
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
