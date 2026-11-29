#!/usr/bin/env bash
# Serve Inkling-2-Mini for agentic coding, the profile picked by the GPU:
#   RTX 3090 / 4090 (24 GB): ~512K tokens of context. INT8 dense weights, k8v4 KV cache (8-bit keys, 4-bit values),
#                            embedding table in host RAM, no image tower, prefill chunk 2048.
#   16 GB RTX 40 series      the same plus the MXFP8 experts of layers 20-23 re-encoded as NVFP4 at load (--experts
#   (e.g. 4070 Ti Super):    nvfp4, 1.9 GB less) and prefill chunk 1024. 262,144 tokens: the first 36,864 positions
#                            of the full-attention caches in GPU memory (77,824 with SPEC=0, which decodes 128 instead
#                            of 210-240 tokens/s), the rest in pinned host RAM (--kv-gpu-tokens), so a conversation
#                            slows down as it grows past them (~100 tokens/s at 64K, ~43 at 128K, ~18 at 256K); the
#                            drafter sees the last 32,768 tokens; parking 4 GB. MAX_CTX=36864 keeps it all on the GPU.
#   RTX 5090 (32 GB):        FP8 dense weights and FP8 KV cache (its hardware path), images on, prefill chunk 3072;
#                            512,000 tokens fit on paper (~8 GiB of KV beside ~20.4 GiB) but are untested.
# All of them: the DSpark drafter (unless SPEC=0), and conversations parked in host RAM when another one runs.
#   ./start.sh <Inkling-2-Mini folder> [more ingine-serve flags; use --dense / --kv-cache (not --dense-fp8 /
#   --kv-fp8) to change the profile's formats, and MAX_CTX for the context]
# Environment: PORT (8003), MAX_CTX (24/32 GB: 512000, the 24 GB cards hold 524,288 but keep ~150 MiB of headroom;
# 16 GB: 262144), SPEC (1; 0 turns the drafter off), BIN.
set -euo pipefail
MODEL=${1:?usage: ./start.sh <Inkling-2-Mini folder> [more ingine-serve flags]}
shift
ROOT=$(cd "$(dirname "$0")" && pwd)
gpu=${CUDA_VISIBLE_DEVICES:-0}
gpu=${gpu%%,*}
IFS=', ' read -r cc mem_mib < <(nvidia-smi -i "$gpu" --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits | head -1)
SPEC=${SPEC:-1}
CTX=512000
case "$cc" in
  8.6 | 8.9)
    BUILD=build-ampere
    if (( mem_mib < 20000 )); then
      [[ "$cc" == 8.9 ]] || echo "start.sh: the 16 GB profile is tested on compute capability 8.9 only" >&2
      (( mem_mib >= 16000 )) || { echo "start.sh: no profile for $mem_mib MiB of GPU memory (at least 16 GB)" >&2; exit 1; }
      PROFILE=(--dense int8 --experts nvfp4 --kv-cache k8v4 --embed-host --no-vision --prefill-chunk 1024)
      if [[ "$SPEC" == 0 ]]; then gpu_tokens=77824; else gpu_tokens=36864; PROFILE+=(--draft-ctx 32768); fi
      CTX=262144
      # past the GPU's positions the caches spill into pinned host RAM: keep conversation parking small beside them
      if (( ${MAX_CTX:-$CTX} > gpu_tokens )); then PROFILE+=(--kv-gpu-tokens "$gpu_tokens" --park-host-mb 4096); fi
    else
      PROFILE=(--dense int8 --kv-cache k8v4 --embed-host --no-vision --prefill-chunk 2048)
    fi ;;
  12.*)
    BUILD=build-install
    PROFILE=(--dense fp8 --kv-cache fp8 --prefill-chunk 3072) ;;
  *)
    echo "start.sh: no profile for this GPU (compute capability $cc)" >&2
    exit 1 ;;
esac
[[ "$SPEC" == 0 ]] || PROFILE+=(--spec --spec-threshold 0.8)
BIN=${BIN:-$ROOT/native/$BUILD/apps/serve/ingine-serve}
exec "$BIN" --engine --model-dir "$MODEL" --port "${PORT:-8003}" --max-ctx "${MAX_CTX:-$CTX}" "${PROFILE[@]}" "$@"
