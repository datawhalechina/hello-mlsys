#!/usr/bin/env bash
set -eu
cd /work
echo '760801b1ec324bcebd44f280a287be73e57a1c9ee276a4336c3d839ccb60b88e  ly395llama.tgz' | sha256sum -c -
tar xzf ly395llama.tgz
cd llama.cpp-b7782
export ROCM_PATH=$(hipconfig -p) HIP_PATH=$(hipconfig -p)
cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6 --target llama-server llama-perplexity
