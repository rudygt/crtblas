CXX ?= g++
CXXFLAGS ?= -O3
BASE_CXXFLAGS := -std=c++17 -Wall -Wextra -fPIC -Iinclude -Ibuild

# Auto-detect system Vulkan SDK/headers or fall back to local third_party/vulkan-local
ifneq ($(shell pkg-config --exists vulkan 2>/dev/null && echo yes),)
    VK_INC := $(shell pkg-config --cflags vulkan)
    VK_LIB := $(shell pkg-config --libs vulkan)
else
    ifneq ($(wildcard /usr/include/vulkan/vulkan.h),)
        VK_INC :=
    else ifneq ($(wildcard third_party/vulkan-local/usr/include/vulkan/vulkan.h),)
        VK_INC := -Ithird_party/vulkan-local/usr/include
    else
        $(error Vulkan headers not found. Install libvulkan-dev / vulkan-headers)
    endif
    VK_SO1 := $(shell ldconfig -p 2>/dev/null | awk '/libvulkan\.so\.1/{print $$NF; exit}')
    VK_LIB := $(if $(VK_SO1),$(VK_SO1),-lvulkan)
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

SHADERS := split_matrix split_f128 gemm_dp4a gemm_coopmat reconstruct reconstruct_f128 native_fp64
SPV_FILES := $(patsubst %,build/spv/%.spv,$(SHADERS))

.PHONY: all clean

all: build/libcrtblas.so build/libcrtblas_shim.so build/libflexiblas_hook_crtblas.so build/libflexiblas_hook_crtblas64.so build/test_crtblas build/test_edge_cases build/test_qgemm

build/spv/%.spv: shaders/%.comp
	@mkdir -p build/spv
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.3 $@

build/spv_embed.hpp: $(SPV_FILES) tools/embed_spv.py
	python3 tools/embed_spv.py $@ $(SPV_FILES)

build/libcrtblas.so: src/crtblas.cpp include/crtblas.h build/spv_embed.hpp
	@mkdir -p build
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) $(VK_INC) -shared -o $@ src/crtblas.cpp $(VK_LIB) -lpthread

build/libcrtblas_shim.so: src/blas_shim.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -shared -o $@ src/blas_shim.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/libflexiblas_hook_crtblas.so: src/flexiblas_hook.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -shared -o $@ src/flexiblas_hook.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/libflexiblas_hook_crtblas64.so: src/flexiblas_hook.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -DFLEXIBLAS_INTEGER8 -shared -o $@ src/flexiblas_hook.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/test_crtblas: tests/test_crtblas.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ tests/test_crtblas.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_edge_cases: tests/test_edge_cases.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ tests/test_edge_cases.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_qgemm: tests/test_qgemm.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -fopenmp -o $@ tests/test_qgemm.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -lquadmath

clean:
	rm -rf build
