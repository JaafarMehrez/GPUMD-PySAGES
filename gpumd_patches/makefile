###########################################################
# Note: 
# 1) You can modify -arch=sm_60 according to 
#    your GPU architecture.
# 2) For Windows systems, if you get errors like 
#    c1xx : fatal error C1083: Cannot open source file: ...
#    You can consider removing -Xcompiler "/wd 4819"
# 3) Add -DUSE_PLUMED to CFLAGS when use the PLUMED plugin
#    and remove it otherwise.
###########################################################


###########################################################
# some flags
###########################################################
CC = nvcc
CUDA_ARCH=-arch=sm_60
WARN_FLAGS = -Wall -Wextra
WARN_FLAGS += -Wnull-dereference -Wformat-security
WARN_FLAGS += -Wduplicated-cond -Wlogical-op
WARN_FLAGS += -Wcast-qual -Wvla
ifdef OS # For Windows with the cl.exe compiler
CFLAGS = -O3 $(CUDA_ARCH)
# nvcc supports -MMD only on Linux.
DEPFLAGS = -MD
else # For linux
# -fPIC is required so that the nvcc-compiled objects can be linked into the
# shared Python extension module (gpumd.so) by the pygpumd target.
CFLAGS = -std=c++14 -O3 $(CUDA_ARCH) -Xcompiler="$(WARN_FLAGS)" -Xcompiler -fPIC
DEPFLAGS = -MMD
endif
DEPFLAGS += -MP -MF $(basename $@).d -MT $@
ifeq ($(GNEP_TEST_DIAGNOSTICS),1)
CFLAGS += -DGNEP_TEST_DIAGNOSTICS
endif
ifeq ($(GNEP_TEST_FIXED_SCALER),1)
CFLAGS += -DUSE_FIXED_SCALER
endif
INC = -I./
LDFLAGS = 
LIBS = -lcublas -lcusolver -lcufft
NESK_LIBS = -lcublas -lcusolver
NEP_LIBS =
GNEP_LIBS =
ifndef OS
LIBS += -lpthread
NEP_NVRTC_SUPPORTED := $(shell $(CC) --version 2>/dev/null | awk '/release/ {split($$5,v,"."); if (v[1]>11 || (v[1]==11 && v[2]+0>=5)) print "yes"}')
ifeq ($(NEP_NVRTC_SUPPORTED),yes)
NEP_CUDA_BIN := $(shell dirname "$$(readlink -f "$$(command -v $(firstword $(CC)))")")
NEP_LIBS += -L"$(NEP_CUDA_BIN)/../lib64" -L"$(NEP_CUDA_BIN)/../lib64/stubs" \
            -lnvrtc_static -lnvrtc-builtins_static -lnvptxcompiler_static -lcuda -lpthread -ldl -lrt
NEP_JIT_MANIFEST := main_nep/common/nep_jit_sources.txt
NEP_JIT_GENERATOR := nep_jit_embed
NEP_JIT_FILES := $(shell cat $(NEP_JIT_MANIFEST))
NEP_JIT_HEADER := nep_jit_sources_generated.cuh
endif
GNEP_LIBS += -lpthread
endif

# ---- Python / pybind11 configuration (for pygpumd target) ----
PYGPUMD_SRC = main_gpumd/gpumd_python.cpp
PYBIND11_INC  := $(shell python3 -m pybind11 --includes 2>/dev/null)
PYTHON_CFLAGS := $(shell python3-config --cflags 2>/dev/null)
PYTHON_LDFLAGS:= $(shell python3-config --ldflags --embed 2>/dev/null)
# If python3-config fails, fall back to simpler flags
ifeq ($(PYTHON_CFLAGS),)
  PYTHON_CFLAGS = -I/usr/include/python3
  PYTHON_LDFLAGS = -lpython3
endif
# CUDA include path: needed because run.cuh transitively includes
# headers that require curand_kernel.h.
ifneq ($(wildcard /usr/local/cuda/include/curand_kernel.h),)
  CUDA_INC := /usr/local/cuda/include
else
  CUDA_INC ?= /usr/local/cuda/targets/x86_64-linux/include
endif
# CUDA library path: needed for linking cublas, cusolver, cufft, cudart
CUDA_LIB := $(shell \
  pkg-config --libs cuda 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($$i ~ /^-L/) print substr($$i,3)}' | head -1 || \
  echo '/usr/local/cuda/targets/x86_64-linux/lib')
ifeq ($(wildcard $(CUDA_LIB)/libcusolver.so),)
  ifneq ($(wildcard /usr/local/cuda/lib64/libcusolver.so),)
    CUDA_LIB := /usr/local/cuda/lib64
  else
    CUDA_LIB ?= /usr/local/cuda/targets/x86_64-linux/lib
  endif
endif
# --------------------------------------------------------------


###########################################################
# source files
###########################################################
SOURCES_GPUMD =                   \
	$(wildcard main_gpumd/*.cu)   \
	$(wildcard minimize/*.cu)     \
	$(wildcard phonon/*.cu)       \
	$(wildcard integrate/*.cu)    \
	$(wildcard integrate/*/*.cu) \
	$(wildcard mc/*.cu)           \
	$(wildcard force/*.cu)        \
	$(wildcard force/*/*.cu)      \
	$(wildcard measure/*.cu)      \
	$(wildcard measure/*/*.cu)      \
	$(wildcard model/*.cu)        \
	$(wildcard utilities/*.cu)   \
	$(wildcard utilities/*/*.cu)
SOURCES_NEP =                     \
	$(wildcard main_nep/*.cu)     \
	$(wildcard main_nep/*/*.cu)   \
	$(wildcard utilities/*.cu)   \
	$(wildcard utilities/*/*.cu)
SOURCES_GNEP =                     \
	$(wildcard main_gnep/*.cu)     \
	$(wildcard utilities/*.cu)   \
	$(wildcard utilities/*/*.cu)

SOURCES_NESK =                    \
	$(wildcard main_nesk/*.cu)    \
	utilities/error.cu           \
	utilities/main_common.cu


###########################################################
# object files
###########################################################
ifdef OS # For Windows with the cl.exe compiler
OBJ_GPUMD = $(SOURCES_GPUMD:.cu=.obj)
OBJ_NEP = $(SOURCES_NEP:.cu=.obj)
OBJ_NESK = $(SOURCES_NESK:.cu=.obj)
OBJ_GNEP = $(SOURCES_GNEP:.cu=.obj)
else
OBJ_GPUMD = $(SOURCES_GPUMD:.cu=.o)
OBJ_NEP = $(SOURCES_NEP:.cu=.o)
OBJ_NESK = $(SOURCES_NESK:.cu=.o)
OBJ_GNEP = $(SOURCES_GNEP:.cu=.o)
endif


###########################################################
# compiler-generated header dependencies
###########################################################
OBJECTS = $(sort $(OBJ_GPUMD) $(OBJ_NEP) $(OBJ_NESK) $(OBJ_GNEP))
DEPFILES = $(addsuffix .d,$(basename $(OBJECTS)))


###########################################################
# executables
###########################################################
.PHONY: all clean pygpumd

all: gpumd nep nesk

gpumd: $(OBJ_GPUMD)
	$(CC) $(LDFLAGS) $^ -o $@ $(LIBS)
	@echo =================================================
	@echo The gpumd executable is successfully compiled!
	@echo =================================================
nep: $(OBJ_NEP)
	$(CC) $(LDFLAGS) $^ -o $@ $(LIBS) $(NEP_LIBS)
	@echo =================================================
	@echo The nep executable is successfully compiled!
	@echo =================================================
gnep: $(OBJ_GNEP)
	$(CC) $(LDFLAGS) $^ -o $@ $(LIBS) $(GNEP_LIBS)
	@echo =================================================
	@echo The gnep executable is successfully compiled!
	@echo =================================================

nesk: $(OBJ_NESK)
	$(CC) $(LDFLAGS) $^ -o $@ $(NESK_LIBS)
	@echo =================================================
	@echo The nesk executable is successfully compiled!
	@echo =================================================


############################################################
# pygpumd: Python extension module for PySAGES integration
############################################################
ifdef OS
PYGPUMD_OBJ = $(PYGPUMD_SRC:.cpp=.obj)
else
PYGPUMD_OBJ = $(PYGPUMD_SRC:.cpp=.o)
endif

PY_OBJ_GPUMD = $(filter-out %/main.o %/main.obj,$(OBJ_GPUMD)) $(PYGPUMD_OBJ)

pygpumd: CFLAGS += -DUSE_PYSAGES
pygpumd: $(PY_OBJ_GPUMD)
ifdef OS
	@echo Windows Python module build not yet implemented in makefile.
else
	g++ -shared -fPIC $(LDFLAGS) $^ -o gpumd.so \
	  -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) \
	  $(LIBS) -lcudart $(PYTHON_LDFLAGS)
	@echo =================================================
	@echo The gpumd Python module is successfully compiled!
	@echo =================================================
endif


###########################################################
# rules for building object files
###########################################################
ifdef OS # for Windows
$(OBJECTS): %.obj: %.cu
	$(CC) $(CFLAGS) $(INC) $(DEPFLAGS) -c $< -o $@
else # for Linux
$(OBJECTS): %.o: %.cu
	$(CC) $(CFLAGS) $(INC) $(DEPFLAGS) -c $< -o $@
main_gpumd/%.o: main_gpumd/%.cpp $(HEADERS)
	g++ -std=c++14 -O3 -fPIC -DUSE_PYSAGES $(PYBIND11_INC) $(PYTHON_CFLAGS) -I$(CUDA_INC) $(INC) -c $< -o $@
endif

# Generate the embedded source header before compiling the NVRTC translation unit.
ifndef OS
ifeq ($(NEP_NVRTC_SUPPORTED),yes)
main_nep/common/nep_compile.o: $(NEP_JIT_HEADER)
$(NEP_JIT_GENERATOR): main_nep/common/embed_nep_jit.cpp
	$(CXX) $(CXXFLAGS) -std=c++14 -O2 $< -o $@
$(NEP_JIT_HEADER): $(NEP_JIT_GENERATOR) $(NEP_JIT_MANIFEST) $(NEP_JIT_FILES)
	./$(NEP_JIT_GENERATOR) . $(NEP_JIT_MANIFEST) $@
endif
endif

# Rebuild objects whose dependency files are missing, including older builds.
$(foreach obj,$(OBJECTS),$(if $(wildcard $(basename $(obj)).d),,$(obj))): FORCE

.PHONY: all clean FORCE
FORCE:

# Keep dependency targets after all so they cannot change the default goal.
-include $(wildcard $(DEPFILES))


###########################################################
# clean up
###########################################################
clean:
ifdef OS
	del /s *.obj *.d *.exp *.lib *.exe
else
	rm -f */*.o */*/*.o */*.d */*/*.d gpumd nep gnep nesk nep_jit_embed nep_jit_sources_generated.cuh gpumd.so
endif
