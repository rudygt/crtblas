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
        # Expanded only when something that needs the headers is compiled, not for `make packages`.
        VK_INC = $(error Vulkan headers not found. Install libvulkan-dev / vulkan-headers)
    endif
    VK_SO1 := $(shell ldconfig -p 2>/dev/null | awk '/libvulkan\.so\.1/{print $$NF; exit}')
    VK_LIB := $(if $(VK_SO1),$(VK_SO1),-lvulkan)
endif

ifneq ($(shell command -v glslangValidator 2>/dev/null),)
    GLSLANG := glslangValidator
else ifneq ($(wildcard third_party/vulkan-local/usr/bin/glslangValidator),)
    GLSLANG := third_party/vulkan-local/usr/bin/glslangValidator
else
    # Expanded only when a shader is compiled: packaging/build.sh brings compiled shaders.
    GLSLANG = $(error glslangValidator not found. Install glslang-tools)
endif

ifneq ($(shell command -v spirv-val 2>/dev/null),)
    SPIRV_VAL := spirv-val
else ifneq ($(wildcard third_party/vulkan-local/usr/bin/spirv-val),)
    SPIRV_VAL := third_party/vulkan-local/usr/bin/spirv-val
else
    SPIRV_VAL := true
endif

SHADERS := split_matrix split_f128 gemm_dp4a gemm_coopmat gemm_coopmat_khr reconstruct reconstruct_f128 native_fp64 residue_syrk residue_solve verify reconstruct_fast reconstruct_full reconstruct_f128_fast reconstruct_f128_full
SPV_FILES := $(patsubst %,build/spv/%.spv,$(SHADERS))

# `make check` runs on Mesa's CPU Vulkan driver by default (no GPU needed; DP4A path only).
# Use CHECK_DEVICE=<index or name> to test a real GPU, e.g. `make check CHECK_DEVICE=4070`.
CHECK_DEVICE ?= llvmpipe
CHECK_ENV := CRTBLAS_DEVICE="$(CHECK_DEVICE)"
ifneq ($(findstring llvmpipe,$(CHECK_DEVICE)),)
    CHECK_ENV += CRTBLAS_ALLOW_SOFT_DP4A=1
endif
CHECKS := check-edge check-coopmat check-buffers check-split check-transfers check-verify check-zgemm check-fp64 check-fp128 check-accuracy check-shim-symbols check-shim check-crtblas-run check-fork check-eigen check-python check-julia

# Python with numpy-quaddtype and mpmath, for check-python: python3 if it has it, else a temporary uv environment.
# Without either, `make check` skips check-python.
QUAD_PYTHON = $(shell for p in "python3" "uv run -q --no-project --python >=3.12 --with numpy-quaddtype --with mpmath python"; do \
  $$p -c 'import numpy_quaddtype, mpmath' 2>/dev/null && echo "$$p" && break; done)

JULIA ?= julia
HAVE_JULIA = $(shell command -v $(JULIA) 2>/dev/null)

# Only the FP128 eigensolver example needs LAPACK. Without it, `make check` skips check-eigen.
# Fall back to liblapack.so.3 when only the runtime package (no -dev symlink) is installed.
LAPACK_SO3 := $(shell ldconfig -p 2>/dev/null | awk '/liblapack\.so\.3/{print $$NF; exit}')
LAPACK_LIBS ?= $(if $(shell echo 'extern "C" void dsyevd_(); int main() { dsyevd_(); }' | $(CXX) -x c++ - -x none -o /dev/null -llapack 2>/dev/null && echo yes),-llapack,$(LAPACK_SO3))
HAVE_LAPACK = $(shell echo 'extern "C" void dsyevd_(); int main() { dsyevd_(); }' | \
  $(CXX) -x c++ - -x none -o /dev/null $(LAPACK_LIBS) 2>/dev/null && echo yes)

.PHONY: all clean packages check check-device check-flexiblas check-web $(CHECKS)

all: build/libcrtblas.so build/libcrtblas_shim.so build/libflexiblas_hook_crtblas.so build/libflexiblas_hook_crtblas64.so build/test_crtblas build/test_edge_cases build/test_buffers build/test_split build/test_transfers build/test_zgemm build/test_qgemm build/test_coopmat build/test_verify

build/spv/%.spv: shaders/%.comp
	@mkdir -p build/spv
	$(GLSLANG) --target-env vulkan1.3 -V $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.3 $@

# The same shaders with the two checks of crtblas_set_verify, so that they are as fast as before without them
build/spv/%_fast.spv: shaders/%.comp shaders/verify.glsl
	@mkdir -p build/spv
	$(GLSLANG) --target-env vulkan1.3 -V -DVERIFY=1 $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.3 $@

build/spv/%_full.spv: shaders/%.comp shaders/verify.glsl
	@mkdir -p build/spv
	$(GLSLANG) --target-env vulkan1.3 -V -DVERIFY=2 $< -o $@
	$(SPIRV_VAL) --target-env vulkan1.3 $@

build/spv/verify.spv: shaders/verify.glsl

build/spv_embed.hpp: $(SPV_FILES) tools/embed_spv.py
	python3 tools/embed_spv.py $@ $(SPV_FILES)

build/libcrtblas.so: src/crtblas.cpp src/residues.hpp include/crtblas.h build/spv_embed.hpp
	@mkdir -p build
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) $(VK_INC) -shared -o $@ src/crtblas.cpp $(VK_LIB) -lpthread

# Contains all of crtblas and its own C++ runtime: loaded into another program before that program's own
# libraries, the system's libstdc++ would replace a newer one that they need.
build/libcrtblas_shim.so: src/blas_shim.cpp src/blas_shim.map src/refusals.hpp src/crtblas.cpp src/residues.hpp include/crtblas.h build/spv_embed.hpp
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) $(VK_INC) -shared -static-libstdc++ -static-libgcc -Wl,--version-script=src/blas_shim.map -o $@ src/blas_shim.cpp src/crtblas.cpp $(VK_LIB) -ldl -lpthread

build/libflexiblas_hook_crtblas.so: src/flexiblas_hook.cpp src/refusals.hpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -shared -o $@ src/flexiblas_hook.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/libflexiblas_hook_crtblas64.so: src/flexiblas_hook.cpp src/refusals.hpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -DFLEXIBLAS_INTEGER8 -shared -o $@ src/flexiblas_hook.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl -lpthread

build/test_crtblas: tests/test_crtblas.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ tests/test_crtblas.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_edge_cases: tests/test_edge_cases.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ tests/test_edge_cases.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_buffers: tests/test_buffers.cpp examples/fp128_eigen.hpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -fopenmp -o $@ tests/test_buffers.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_split: tests/test_split.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -o $@ tests/test_split.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_transfers: tests/test_transfers.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -o $@ tests/test_transfers.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_zgemm: tests/test_zgemm.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) $(VK_INC) -o $@ tests/test_zgemm.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -ldl

build/test_coopmat: tests/test_coopmat.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ tests/test_coopmat.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_verify: tests/test_verify.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -o $@ tests/test_verify.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas

build/test_qgemm: tests/test_qgemm.cpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -fopenmp -o $@ tests/test_qgemm.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas -lquadmath

# Not part of `all`: only used by check-shim-symbols.
build/libfake_blas.so: tests/test_shim_symbols.cpp
	@mkdir -p build
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -DFAKE_BLAS -shared -o $@ $<

build/test_shim_symbols: tests/test_shim_symbols.cpp build/libfake_blas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -o $@ $< -Lbuild -Wl,-rpath,'$$ORIGIN' -lfake_blas -ldl

# Not part of `all`: needs LAPACK.
build/fp128_eigen: examples/fp128_eigen.cpp examples/fp128_eigen.hpp build/libcrtblas.so
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -fext-numeric-literals -fopenmp -o $@ examples/fp128_eigen.cpp -Lbuild -Wl,-rpath,'$$ORIGIN' -lcrtblas $(LAPACK_LIBS) -lquadmath

# Not part of `all`: crtblas plus the FP128 eigensolver, used by the Python package. It depends on the
# Makefile because packages install whatever is in build/.
build/libcrtblas_eigh.so: src/crtblas.cpp src/residues.hpp src/eigh_capi.cpp src/quad_ops.cpp src/multiprecision.cpp examples/fp128_eigen.hpp include/crtblas.h build/spv_embed.hpp Makefile
	$(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) $(VK_INC) -fext-numeric-literals -fopenmp -shared -o $@ src/crtblas.cpp src/eigh_capi.cpp src/quad_ops.cpp src/multiprecision.cpp $(VK_LIB) -lpthread

# The same library for Windows, cross-compiled with MinGW-w64. The Vulkan import library is generated
# from the functions that are used, because there is no Vulkan SDK for MinGW in Linux distributions.
MINGW ?= x86_64-w64-mingw32-
VK_HEADERS := $(abspath $(firstword $(wildcard third_party/vulkan-local/usr/include /usr/include)))
build/crtblas_eigh.dll: src/crtblas.cpp src/residues.hpp src/eigh_capi.cpp src/quad_ops.cpp src/multiprecision.cpp examples/fp128_eigen.hpp include/crtblas.h build/spv_embed.hpp Makefile
	@mkdir -p build/mingw/include
	ln -sfn $(VK_HEADERS)/vulkan build/mingw/include/vulkan
	ln -sfn $(VK_HEADERS)/vk_video build/mingw/include/vk_video
	$(MINGW)g++-posix $(filter-out -fPIC,$(BASE_CXXFLAGS)) $(CXXFLAGS) -Ibuild/mingw/include -c -o build/mingw/crtblas.o src/crtblas.cpp
	$(MINGW)g++-posix $(filter-out -fPIC,$(BASE_CXXFLAGS)) $(CXXFLAGS) -fopenmp -c -o build/mingw/eigh_capi.o src/eigh_capi.cpp
	$(MINGW)g++-posix $(filter-out -fPIC,$(BASE_CXXFLAGS)) $(CXXFLAGS) -c -o build/mingw/quad_ops.o src/quad_ops.cpp
	$(MINGW)g++-posix $(filter-out -fPIC,$(BASE_CXXFLAGS)) $(CXXFLAGS) -fopenmp -c -o build/mingw/multiprecision.o src/multiprecision.cpp
	{ echo "LIBRARY vulkan-1.dll"; echo EXPORTS; $(MINGW)nm -u build/mingw/crtblas.o | grep -o "vk[A-Z].*"; } > build/mingw/vulkan-1.def
	$(MINGW)dlltool -d build/mingw/vulkan-1.def -l build/mingw/libvulkan-1.a
	$(MINGW)g++-posix -shared -static -s -fopenmp -Wl,--export-all-symbols -o $@ build/mingw/crtblas.o build/mingw/eigh_capi.o build/mingw/quad_ops.o build/mingw/multiprecision.o build/mingw/libvulkan-1.a

# Source, Linux and Windows Python packages in dist/. Needs Docker.
packages:
	packaging/build.sh

check: $(CHECKS)
	@echo "ALL CHECKS PASS on '$(CHECK_DEVICE)'$(if $(HAVE_LAPACK),, (check-eigen SKIPPED: LAPACK not found))$(if $(QUAD_PYTHON),, (check-python SKIPPED: numpy-quaddtype not found))$(if $(HAVE_JULIA),, (check-julia SKIPPED: Julia not found))"

check-device: all
	@$(CHECK_ENV) ./build/test_edge_cases "$(CHECK_DEVICE)" >/dev/null 2>build/check-device.log || \
	  { ! grep -q "Failed to open device" build/check-device.log || \
	    { echo "No usable Vulkan device '$(CHECK_DEVICE)'. For the CPU driver, install mesa-vulkan-drivers."; exit 1; }; }

check-edge: check-device
	$(CHECK_ENV) ./build/test_edge_cases "$(CHECK_DEVICE)"

check-coopmat: check-device
	$(CHECK_ENV) ./build/test_coopmat "$(CHECK_DEVICE)"

check-buffers: check-device
	$(CHECK_ENV) ./build/test_buffers "$(CHECK_DEVICE)"

check-split: check-device
	$(CHECK_ENV) ./build/test_split "$(CHECK_DEVICE)"

check-transfers: check-device
	$(CHECK_ENV) ./build/test_transfers "$(CHECK_DEVICE)"

check-verify: check-device
	$(CHECK_ENV) ./build/test_verify "$(CHECK_DEVICE)"

check-zgemm: check-device
	$(CHECK_ENV) ./build/test_zgemm "$(CHECK_DEVICE)"

check-fp64: check-device
	$(CHECK_ENV) python3 tests/verify_all_gpus.py "$(CHECK_DEVICE)"

check-fp128: check-device
	$(CHECK_ENV) python3 tests/verify_f128_all_gpus.py "$(CHECK_DEVICE)"

check-accuracy: check-device
	$(CHECK_ENV) python3 tests/accuracy_report.py "$(CHECK_DEVICE)"

check-shim-symbols: check-device build/test_shim_symbols
	$(CHECK_ENV) CRTBLAS_MIN_OPS=100000 CRTBLAS_MIN_AI=0 LD_PRELOAD=$(CURDIR)/build/libcrtblas_shim.so ./build/test_shim_symbols
	$(CHECK_ENV) CRTBLAS_MIN_OPS=100000 CRTBLAS_MIN_AI=0 ./build/test_shim_symbols --hook build/libflexiblas_hook_crtblas.so
	$(CHECK_ENV) CRTBLAS_MIN_OPS=100000 CRTBLAS_MIN_AI=0 ./build/test_shim_symbols --hook64 build/libflexiblas_hook_crtblas64.so
	@notice() { CRTBLAS_VERBOSE=1 LD_PRELOAD=$(CURDIR)/build/libcrtblas_shim.so "$$@" 2>&1; }; \
	notice ./build/test_shim_symbols --no-calls | grep -q "no DGEMM, DSYRK or ZGEMM call was intercepted" && \
	test -z "$$(notice /bin/true)" || { echo "FAIL: wrong notice about unused shim"; exit 1; }
	$(CHECK_ENV) python3 tests/check_refused.py

# The shim falls back to CPU BLAS silently, so also require that calls were really offloaded.
define run_shim
	@$(CHECK_ENV) CRTBLAS_VERBOSE=1 $(2) LD_PRELOAD=$(CURDIR)/build/libcrtblas_shim.so \
	  python3 $(1) >build/$@.log 2>&1 || { cat build/$@.log; exit 1; }
	@cat build/$@.log
	@grep -q "Summary: offloaded=[1-9]" build/$@.log || { echo "FAIL $@: no call was offloaded"; exit 1; }
endef

check-shim: check-device
	$(call run_shim,tests/test_numpy_shim.py,)
	@grep -q "dsyrk(" build/$@.log || { echo "FAIL $@: no DSYRK was offloaded"; exit 1; }

check-crtblas-run: check-device
	@$(CHECK_ENV) CRTBLAS_LIBRARY=$(CURDIR)/build/libcrtblas.so \
	  python3 python/crtblas_run.py -v python3 tests/test_numpy_shim.py >build/$@.log 2>&1 || { cat build/$@.log; exit 1; }
	@cat build/$@.log
	@grep -q "Summary: offloaded=[1-9]" build/$@.log || { echo "FAIL $@: no call was offloaded"; exit 1; }
	@grep -q "dsyrk(" build/$@.log || { echo "FAIL $@: no DSYRK was offloaded"; exit 1; }

check-fork: check-device
	$(call run_shim,tests/test_fork_shim.py,CRTBLAS_ACCURACY=fast)

ifneq ($(filter check check-eigen,$(MAKECMDGOALS)),)
ifeq ($(HAVE_LAPACK),yes)
check-eigen: build/fp128_eigen
endif
endif
check-eigen: check-device
	@if [ -z "$(HAVE_LAPACK)" ]; then \
	  echo "SKIP check-eigen: LAPACK not found (install liblapack-dev or set LAPACK_LIBS)"; \
	else \
	  $(CHECK_ENV) ./build/fp128_eigen --device "$(CHECK_DEVICE)" check; \
	fi

check-python: check-device build/libcrtblas_eigh.so
	@python="$(QUAD_PYTHON)"; if [ -z "$$python" ]; then \
	  echo "SKIP check-python: needs uv, or Python 3.12+ with numpy-quaddtype and mpmath"; \
	else \
	  $(CHECK_ENV) CRTBLAS_LIBRARY=$(CURDIR)/build/libcrtblas_eigh.so PYTHONPATH=python $$python tests/test_python.py; \
	fi

check-julia: check-device build/libcrtblas_eigh.so
	@if [ -z "$(HAVE_JULIA)" ]; then \
	  echo "SKIP check-julia: Julia not found (set JULIA=/path/to/julia)"; \
	else \
	  $(CHECK_ENV) CRTBLAS_LIBRARY=$(CURDIR)/build/libcrtblas_eigh.so \
	    $(JULIA) --startup-file=no --project=julia -e 'using Pkg; Pkg.test()'; \
	fi

# Not part of `check`: needs a FlexiBLAS 3.x installation (LP64 and/or ILP64).
# Not part of `check`: needs Node.js and the WebGPU library of Chrome, which npm downloads.
check-web: check-device build/libcrtblas_eigh.so
	@test -d build/web/node_modules/webgpu || npm install --silent --no-audit --no-fund --prefix build/web webgpu
	@python="$(QUAD_PYTHON)"; test -n "$$python" || { echo "check-web needs uv, or Python 3.12+ with numpy-quaddtype and mpmath"; exit 1; }; \
	  $(CHECK_ENV) CRTBLAS_LIBRARY=$(CURDIR)/build/libcrtblas_eigh.so PYTHONPATH=python NODE_PATH_WEBGPU=build/web \
	  $$python tests/check_web.py "$(CHECK_DEVICE)"

# The CPU part of the browser demo. The result is in the repository, so only a change of quad.cpp needs Zig.
ZIG ?= zig
web/quad.wasm: web/quad.cpp
	$(ZIG) c++ -target wasm32-freestanding -mcpu=generic+simd128 -O3 -fno-exceptions -Wall -Wextra -Wl,--no-entry -Wl,--strip-all -o $@ $<
	chmod 644 $@

check-flexiblas: check-device
	@test -n "$(FLEXIBLAS_LIBDIR)" || { echo "Usage: make check-flexiblas FLEXIBLAS_LIBDIR=/path/to/dir/with/libflexiblas.so"; exit 1; }
	$(CHECK_ENV) CXX="$(CXX)" python3 tests/check_flexiblas.py "$(FLEXIBLAS_LIBDIR)" "$(CHECK_DEVICE)"

clean:
	rm -rf build
