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
  # The kernel is embedded as data (include_bytes), not in an .nv_fatbin section, so
  # cuobjdump cannot find it in the binary itself: cut the fatbin out by its magic
  # (50 ED 55 BA; header size at +6, payload size at +8), as verify-fatbin.ps1 does.
  offset=$(LC_ALL=C grep -obUaP "\x50\xED\x55\xBA" "$binary" | head -n 1 | cut -d: -f1 || true)
  test -n "$offset" || { echo "CUDA fatbin magic 50 ED 55 BA was not found" >&2; exit 1; }
  header=$(od -An -t u2 -j $((offset + 6)) -N 2 "$binary" | tr -d " ")
  payload=$(od -An -t u8 -j $((offset + 8)) -N 8 "$binary" | tr -d " ")
  size=$((header + payload))
  tail -c +$((offset + 1)) "$binary" | head -c "$size" > /tmp/kernels.fatbin
  test "$(stat -c %s /tmp/kernels.fatbin)" -eq "$size" || { echo "the CUDA fatbin header has an invalid length" >&2; exit 1; }
  listing=$(cuobjdump --list-elf /tmp/kernels.fatbin; cuobjdump --list-ptx /tmp/kernels.fatbin)
  for target in sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_120; do
    grep -q "$target" <<<"$listing" || { echo "missing $target" >&2; exit 1; }
  done
  grep -q "sm_120.ptx" <<<"$listing" || { echo "missing compute_120 PTX" >&2; exit 1; }
  echo "CUDA fatbin contains sm_61 through sm_120 cubins and compute_120 PTX."
'
