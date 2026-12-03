#!/usr/bin/env bash
set -euo pipefail

archive=${1:?usage: verify-fatbin.sh ARCHIVE [IMAGE]}
image=${2:-nvidia/cuda:12.8.1-devel-ubuntu20.04@sha256:30c856f86af19ad8779e1658c79ce233ed7c8b34ec19a03b347a5e904b8f8284}
repo=$(cd "$(dirname "$archive")/.." && pwd)
archive_name=$(basename "$archive")

docker run --rm -v "$repo:/src:ro" "$image" bash -ceu '
  mkdir -p /tmp/package
  tar -xzf "/src/dist/'"$archive_name"'" -C /tmp/package
  binary=$(find /tmp/package -type f -name btcpuzzle -print -quit)
  test -n "$binary"
  listing=$(cuobjdump --list-elf "$binary"; cuobjdump --list-ptx "$binary")
  for target in sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_120; do
    grep -q "$target" <<<"$listing" || { echo "missing $target" >&2; exit 1; }
  done
  grep -q "sm_120.ptx" <<<"$listing" || { echo "missing compute_120 PTX" >&2; exit 1; }
  echo "CUDA fatbin contains sm_61 through sm_120 cubins and compute_120 PTX."
'
