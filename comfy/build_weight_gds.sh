#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 3 ]]; then
    printf 'Usage: bash %s CUDA_HOME [OUTPUT_SO] [CUDA_LIB_DIR]\n' "$0" >&2
    exit 2
fi

source_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cuda_home="$(realpath -- "$1")"
output="$(realpath -m -- "${2:-$source_dir/libcomfy_weight_gds.so}")"
cuda_lib_dir="$(realpath -- "${3:-$cuda_home/lib64}")"
mkdir -p -- "$(dirname -- "$output")"
temporary="$(mktemp -- "$output.XXXXXXXX")"
trap 'rm -f -- "$temporary"' EXIT

"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -pthread -Wall -Wextra \
    -I"$cuda_home/include" "$source_dir/gds_weight_reader.cpp" \
    -L"$cuda_lib_dir" -Wl,-rpath,"$cuda_lib_dir" -Wl,-z,defs \
    -lcufile -lcudart -o "$temporary"
mv -f -- "$temporary" "$output"
printf '%s\n' "$output"
