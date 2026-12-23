CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC -Iinclude -Ibuild

# Auto-detect system Vulkan SDK/headers or fall back to local third_party/vulkan-local
ifneq ($(wildcard /usr/include/vulkan/vulkan.h),)
    VK_INC :=
else ifneq ($(wildcard third_party/vulkan-local/usr/include/vulkan/vulkan.h),)
    VK_INC := -Ithird_party/vulkan-local/usr/include
else
    $(error Vulkan headers not found. Install libvulkan-dev or run scripts/fetch_vulkan_local.sh)
endif

ifneq ($(shell command -v glslangValidator 2>/dev/null),)
    GLSLANG := glslangValidator
else ifneq ($(wildcard third_party/vulkan-local/usr/bin/glslangValidator),)
    GLSLANG := third_party/vulkan-local/usr/bin/glslangValidator
else
    $(error glslangValidator not found. Install glslang-tools)
endif

ifneq ($(shell command -v spirv-val 2>/dev/null),)
    SPIRV_VAL := spirv-val
else ifneq ($(wildcard third_party/vulkan-local/usr/bin/spirv-val),)
    SPIRV_VAL := third_party/vulkan-local/usr/bin/spirv-val
else
    SPIRV_VAL := true
endif

# Link against libvulkan.so.1 directly if unversioned libvulkan.so symlink isn't installed
VK_LIB := $(if $(wildcard /usr/lib/x86_64-linux-gnu/libvulkan.so),-lvulkan,/usr/lib/x86_64-linux-gnu/libvulkan.so.1)

SHADERS := split_matrix gemm_dp4a gemm_coopmat reconstruct native_fp64
SPV_FILES := $(patsubst %,build/spv/%.spv,$(SHADERS))

.PHONY: all clean

all: build/libcrtblas.so build/libcrtblas_shim.so build/test_crtblas

build/spv/%.spv: shaders/%.comp
	@mkdir -p build/spv
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.3 $@

build/spv_embed.hpp: $(SPV_FILES) tools/embed_spv.py
	python3 tools/embed_spv.py $@ $(SPV_FILES)

build/libcrtblas.so: src/crtblas.cpp include/crtblas.h build/spv_embed.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(VK_INC) -shared -o $@ src/crtblas.cpp $(VK_LIB) -lpthread

build/libcrtblas_shim.so: src/blas_shim.cpp build/libcrtblas.so
	$(CXX) $(CXXFLAGS) -shared -o $@ src/blas_shim.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/test_crtblas: tests/test_crtblas.cpp build/libcrtblas.so
	$(CXX) $(CXXFLAGS) -o $@ tests/test_crtblas.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

clean:
	rm -rf build
