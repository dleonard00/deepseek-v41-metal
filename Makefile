CXX      = xcrun -sdk macosx clang++
OBJCXX   = xcrun -sdk macosx clang++
METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib

CXXFLAGS    = -O3 -std=c++20 -arch arm64 -DACCELERATE_NEW_LAPACK -I native -I src -I include
OBJCXXFLAGS = -O3 -std=c++20 -fobjc-arc -arch arm64 -I native
METALFLAGS  = -std=metal4.1 -O3 -I metal
LDFLAGS     = -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/ds41.metallib build/libds41_metal.dylib build/ds41-test build/ds41-prof build/ds41-http

build/regex_bridge.o: native/regex_bridge.mm native/regex_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/regex_bridge.mm -o $@

build/http_server.o: src/http_server.cpp src/engine.hpp src/weights.hpp src/engram.hpp src/arena.hpp src/safetensors.hpp src/json_mini.hpp src/tokenizer_bpe.hpp native/metal_bridge.h native/regex_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(CXXFLAGS) -c src/http_server.cpp -o $@

build/ds41-http: build/http_server.o build/metal_bridge.o build/regex_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build/prof_main.o: src/prof_main.cpp src/engine.hpp src/weights.hpp src/engram.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/prof_main.cpp -o $@

build/ds41-prof: build/prof_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

build:
	mkdir -p build

build/kernels_ds41.air: metal/kernels_ds41.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_ds41.metal -o $@

build/kernels_r6.air: metal/kernels_r6.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_r6.metal -o $@

build/kernels_r7.air: metal/kernels_r7.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_r7.metal -o $@

build/kernels_r8.air: metal/kernels_r8.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_r8.metal -o $@

build/kernels_r9.air: metal/kernels_r9.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_r9.metal -o $@

build/kernels_r10.air: metal/kernels_r10.metal metal/common.metal | build
	$(METAL) $(METALFLAGS) -c metal/kernels_r10.metal -o $@

build/ds41.metallib: build/kernels_ds41.air build/kernels_r6.air build/kernels_r7.air build/kernels_r8.air build/kernels_r9.air build/kernels_r10.air
	$(METALLIB) $^ -o $@

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(OBJCXX) $(OBJCXXFLAGS) -fPIC -c native/metal_bridge.mm -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/engram.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -fPIC -c src/c_api.cpp -o $@

build/libds41_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) -shared $^ $(LDFLAGS) -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/engram.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(CXXFLAGS) -c src/test_main.cpp -o $@

build/ds41-test: build/test_main.o build/metal_bridge.o
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build
