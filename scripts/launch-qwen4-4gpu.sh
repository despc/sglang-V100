#!/usr/bin/env bash
# Local TP4 profile for mixed V100 and Blackwell cards under nvdriver.
# Set NV_RUN, SGLANG_VENV, and MODEL_PATH to override the host paths.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
nv_run=${NV_RUN:-$HOME/nvdriver/target/nv-run.sh}
model_path=${MODEL_PATH:-/mnt/data/models/Qwen4-35B-A3B-FP8}

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.9}
export PATH="$CUDA_HOME/bin:$PATH"
export VENV=${SGLANG_VENV:-/mnt/data/sglang-v100-venv}
export PYTHONPATH="$repo_dir/python${PYTHONPATH:+:$PYTHONPATH}"

# Keep all caches and JIT outputs on /mnt/data (not /)
CACHE_ROOT=${SGLANG_V100_CACHE_DIR:-/mnt/data/sglang-v100-cache}
export TMPDIR=${SGLANG_TMPDIR:-/mnt/data/pip-tmp}
mkdir -p \
  "$CACHE_ROOT/triton" \
  "$CACHE_ROOT/inductor" \
  "$CACHE_ROOT/tvm-ffi" \
  "$CACHE_ROOT/flashinfer" \
  "$CACHE_ROOT/tilelang" \
  "$CACHE_ROOT/torch_ext" \
  "$CACHE_ROOT/ext/fp16_moe" \
  "$CACHE_ROOT/ext/fp8_moe" \
  "$CACHE_ROOT/ext/nv2" \
  "$CACHE_ROOT/ext/gdn" \
  "$CACHE_ROOT/ext/attention" \
  "$CACHE_ROOT/ext/v100w" \
  "$CACHE_ROOT/ext/w8a16" \
  "$CACHE_ROOT/ext/grouped_qsa_hmma" \
  "$TMPDIR"

export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/inductor"
export TVM_FFI_CACHE_DIR="$CACHE_ROOT/tvm-ffi"
export FLASHINFER_WORKSPACE_BASE="$CACHE_ROOT/flashinfer"
export TILELANG_CACHE_DIR="$CACHE_ROOT/tilelang"
export TORCH_EXTENSIONS_DIR="$CACHE_ROOT/torch_ext"
export SGLANG_SM70_FP16_MOE_BUILD_DIR="$CACHE_ROOT/ext/fp16_moe"
export SGLANG_SM70_FP8_MOE_BUILD_DIR="$CACHE_ROOT/ext/fp8_moe"
export SGLANG_SM70_NV2_BUILD_DIR="$CACHE_ROOT/ext/nv2"
export SGLANG_SM70_GDN_BUILD_DIR="$CACHE_ROOT/ext/gdn"
export SGLANG_V100_DECODE_CUDA_BUILD_DIR="$CACHE_ROOT/ext/attention"
export SGLANG_SM70_V100W_BUILD_DIR="$CACHE_ROOT/ext/v100w"
export SGLANG_SM70_W8A16_BUILD_DIR="$CACHE_ROOT/ext/w8a16"
export SGLANG_SM70_GROUPED_QSA_HMMA_BUILD_DIR="$CACHE_ROOT/ext/grouped_qsa_hmma"
export SGLANG_SHM_CUSTOM_AR_BUILD_DIR="${SGLANG_SHM_CUSTOM_AR_BUILD_DIR:-$CACHE_ROOT/ext/shm_ar}"

# Never download anything from HuggingFace
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0

# Heterogeneous 4-GPU setup:
#   dev 0 = RTX 5080 (SM 12.0, 15.11 GiB)
#   dev 1 = RTX 5070 Ti (SM 12.0, 15.11 GiB)
#   dev 2 = Tesla V100-PCIE-32GB (SM 7.0, 31.50 GiB)
#   dev 3 = Tesla V100-SXM2-32GB (SM 7.0, 31.50 GiB)
# Putting V100 first ensures ServerArgs picks V100-safe FP16 defaults;
# SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1 isolates each TP worker to its own GPU
# so V100 ranks load sgl_kernel/sm70 and Blackwell ranks load sgl_kernel/sm100!
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,0,1}"
export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1
# Heterogeneous VRAM (32 GiB V100 + 16 GiB RTX 5080/5070 Ti): allow TP memory imbalance
export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0

# PCIe/SHM-safe NCCL across heterogeneous SM70 + SM120
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export NCCL_SHM_DISABLE=0
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Force FP16 activations/states (required for V100 SM 7.0 compatibility)
export SGLANG_SM70_FORCE_FP16=1
export SGLANG_MAMBA_CONV_DTYPE=float16
export SGLANG_MAMBA_SSM_DTYPE=float16
export SGLANG_MM_PREPROCESS_ON_CPU=1
export SGLANG_SM70_JIT_HEADROOM_GB=1.5

# Disable NVLink-only SM70 P2P paths and .v100w disk cache
export SGLANG_SM70_NV2_P2P=0
export SGLANG_SM70_NV2_FUSED_MOE_RS=0
export SGLANG_SM70_BRANCH_HC=0
export SGLANG_SM70_NV2_WEIGHT_ARENA=0
export SGLANG_SM70_SP_HC=0
export SGLANG_SM70_FAST_PACK=0
export SGLANG_SM70_AR_PUSH16=0
export SGLANG_SM70_PROMPT_LOOKUP=0
export SGLANG_SM70_MTP_TAIL_PRUNE="${SGLANG_SM70_MTP_TAIL_PRUNE:-1}"
# Critical for heterogeneous TP (SM70 + SM120): all ranks must execute logits all_gather in sync!
export SGLANG_SM70_DEFER_LOGITS_GATHER=0
export SGLANG_SM70_MTP_LOCAL_TOP1="${SGLANG_SM70_MTP_LOCAL_TOP1:-1}"

# Per-device SM70 kernels (internally gated by get_device_capability == (7, 0))
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-0}"
export SGLANG_SM70_FP8_MOE=1
export SGLANG_SM70_FP16_MOE_NATIVE=1
export SGLANG_SM70_DENSE_GEMV=1
export SGLANG_SM70_W8A16_DENSE="${SGLANG_SM70_W8A16_DENSE:-0}"
export SGLANG_SM70_QWEN_FUSIONS=1
export SGLANG_SM70_MTP_SHARED_GATE="${SGLANG_SM70_MTP_SHARED_GATE:-1}"
export SGLANG_SM70_BATCHED_FUSIONS=1
export SGLANG_SM70_HC_COMBINE_NORM=1
export SGLANG_SM70_QSA_COMBINE=1
export SGLANG_SM70_QSA_FUSED_GRAPH_METADATA="${SGLANG_SM70_QSA_FUSED_GRAPH_METADATA:-1}"
export SGLANG_SM70_CUDA_GDN_DECODE=1
export TORCH_CUDA_ARCH_LIST="7.0;12.0"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

EXTRA_MTP_ARGS=()
SPEC_MODE="${SPEC_MODE:-}"
if [[ -z "$SPEC_MODE" ]]; then
  if [[ "${MTP:-1}" == "1" ]]; then
    SPEC_MODE="mtp"
  else
    SPEC_MODE="none"
  fi
fi

# Use mapped host SHM for small FP16 collectives in the validated MTP profile.
# Set SGLANG_SHM_CUSTOM_AR=0 to use NCCL for all sizes.
if [[ "$SPEC_MODE" == "mtp" ]]; then
  export SGLANG_SHM_CUSTOM_AR="${SGLANG_SHM_CUSTOM_AR:-1}"
fi

if [[ "$SPEC_MODE" == "dflash" ]]; then
  export SGLANG_DFLASH_DRAFT_KV_FP16="${SGLANG_DFLASH_DRAFT_KV_FP16:-1}"
  MEM_FRACTION="${MEM_FRACTION:-0.80}"
  EXTRA_MTP_ARGS+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DFLASH_MODEL_PATH:-/mnt/data/models/Qwen4-35B-A3B-Dflash2}"
    --speculative-dflash-block-size "${DFLASH_BLOCK_SIZE:-8}"
    --speculative-draft-attention-backend "${DFLASH_ATTN_BACKEND:-flash_attn_v100}"
  )
elif [[ "$SPEC_MODE" == "mtp" ]]; then
  EXTRA_MTP_ARGS+=(
    --speculative-algorithm EAGLE
    --speculative-draft-model-path "$model_path"
    --speculative-num-steps "${MTP_STEPS:-3}"
    --speculative-eagle-topk "${MTP_TOPK:-1}"
    --speculative-num-draft-tokens "${MTP_DRAFT_TOKENS:-4}"
  )
fi

exec "$nv_run" "$VENV/bin/python" -m sglang.launch_server \
  --trust-remote-code \
  --model-path "$model_path" \
  --served-model-name Qwen4-35B-A3B-FP8 \
  --dtype float16 \
  --tensor-parallel-size 4 \
  --attention-backend "${ATTN_BACKEND:-triton}" \
  --linear-attn-prefill-backend "${LINEAR_PREFILL_BACKEND:-triton}" \
  --linear-attn-decode-backend triton \
  --kv-cache-dtype "${KV_CACHE_DTYPE:-fp8_e5m2}" \
  --page-size 16 \
  --disable-custom-all-reduce \
  --mem-fraction-static "${MEM_FRACTION:-0.85}" \
  --context-length "${CONTEXT_LENGTH:-409600}" \
  --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE:-16}" \
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-8192}" \
  --max-prefill-tokens "${MAX_PREFILL_TOKENS:-8192}" \
  --mamba-scheduler-strategy extra_buffer \
  --mamba-full-memory-ratio 0.2 \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8080}" \
  "${EXTRA_MTP_ARGS[@]}" \
  "$@" \
  --max-running-requests 1 \
  --cuda-graph-bs 1
