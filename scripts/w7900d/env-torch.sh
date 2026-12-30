#!/usr/bin/env bash
: "${WORK:=/workspace}" "${MLSYS_DRM:=$(dirname "$(ls /sys/class/drm/card*/device/mem_info_vram_used | head -1)")}"; export WORK MLSYS_DRM
# PyTorch 与 llama.cpp 用的 ROCm 环境（系统 Python 里的 ROCm pip 包）
cd $WORK
export ROCM_PATH=/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel; export ROCM_HOME=$ROCM_PATH HIP_PATH=$ROCM_PATH CMAKE_PREFIX_PATH=$ROCM_PATH HIP_DEVICE_LIB_PATH=$(ls -d $ROCM_PATH/lib/llvm/amdgcn/bitcode $ROCM_PATH/amdgcn/bitcode 2>/dev/null|head -1)
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$ROCM_PATH/lib/rocm_sysdeps/lib PATH=$ROCM_PATH/bin:$ROCM_PATH/lib/llvm/bin:$PATH
