#!/usr/bin/env bash

# Source this file after logging into the cluster:
#   source scripts/training/set-cluster-env.sh

set -euo pipefail

export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/home/ubuntu/ischemist/torchinductor}"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$TORCHINDUCTOR_CACHE_DIR/triton}"

mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

printf 'TORCHINDUCTOR_CACHE_DIR=%s\n' "$TORCHINDUCTOR_CACHE_DIR"
printf 'TRITON_CACHE_DIR=%s\n' "$TRITON_CACHE_DIR"
