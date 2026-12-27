#!/usr/bin/env bash
# The devel package contains librocblas but stores the Tensile data separately.
sdk=/opt/python/lib/python3.14/site-packages
if [[ ! -e $sdk/_rocm_sdk_devel/lib/rocblas ]]; then
    ln -s "$sdk/_rocm_sdk_libraries/lib/rocblas" "$sdk/_rocm_sdk_devel/lib/rocblas"
fi
