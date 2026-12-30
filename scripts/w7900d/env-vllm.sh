#!/usr/bin/env bash
: "${WORK:=/workspace}" "${MLSYS_DRM:=$(dirname "$(ls /sys/class/drm/card*/device/mem_info_vram_used | head -1)")}"; export WORK MLSYS_DRM
# vLLM 用的独立 venv
. $WORK/vllm-venv/bin/activate; unset LD_LIBRARY_PATH ROCM_PATH ROCM_HOME HIP_PATH
export PYTHONPATH=$VIRTUAL_ENV/lib/python3.14/site-packages/_rocm_sdk_core/share/amd_smi FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
