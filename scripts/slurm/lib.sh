#!/usr/bin/env bash
# Shared pieces for the Slurm scripts: cluster environment, judge servers, health wait.
# Usage: source "$(dirname "$0")/lib.sh"   (REPO_DIR is set here)
REPO_DIR=/dpc/kuin0164/zsc/TRIG
VENVS=/dpc/kuin0164/zsc/venv

trig_env() {  # trig_env <venv name: llm | trvg | jev | ff>
  module load intel_h200_gpu; module load cuda/13.0; module load gcc/14.1.0
  source "$VENVS/$1/bin/activate"
  export HF_HOME=/dpc/kuin0164/zsc/hf_home HF_HUB_CACHE=/dpc/kuin0164/zsc/hf_home/hub HF_HUB_DISABLE_XET=1
  export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  # Compile caches must live on node-local disk: Triton's atomic-rename writes race on /dpc (Lustre).
  local cache="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/${USER}/trig_${SLURM_JOB_ID:-local}"; mkdir -p "$cache"
  export VLLM_CACHE_ROOT="$cache/vllm" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
  cd "$REPO_DIR"
}

free_port() { echo $((20000 + ${SLURM_JOB_ID:-$$} % 20000)); }   # unique per job; jobs may share a node

snapshot_dir() {  # snapshot_dir <repo id or local dir> -> local snapshot path (downloads only if missing)
  [[ -d "$1" ]] && { echo "$1"; return 0; }
  python - "$1" <<'PY'
import sys
from huggingface_hub import snapshot_download
try:
    print(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    print(snapshot_download(sys.argv[1]))
PY
}

start_vllm_judge() {  # start_vllm_judge <model> <port> <log>  (sets SERVER_PID; VLLM_JUDGE_FLAGS adds flags,
                      # VLLM_GPU_UTIL is the share of each visible GPU the server may take, default 0.90)
  vllm serve "$1" --host 127.0.0.1 --port "$2" --dtype bfloat16 --max-model-len 32768 \
    --gpu-memory-utilization "${VLLM_GPU_UTIL:-0.90}" --limit-mm-per-prompt '{"image": 2}' --served-model-name "$1" ${VLLM_JUDGE_FLAGS:-} > "$3" 2>&1 &
  SERVER_PID=$!
}

# Qwen3.8-27B, the TRIG judge (protocol criteria). Read from the shared cache, owned by another account
# (read-only here). Served from venv/jev (vLLM 0.31).
QWEN_27B_CACHE=/dpc/kuin0164/hf_home/hub/models--Qwen--Qwen3.8-27B
qwen_27b_dir() { echo "$QWEN_27B_CACHE/snapshots/$(cat "$QWEN_27B_CACHE/refs/main")"; }
start_qwen_judge() {  # start_qwen_judge <model dir> <port> <log>  (sets SERVER_PID)
  VLLM_JUDGE_FLAGS="--enable-prefix-caching --mamba-cache-mode align ${VLLM_JUDGE_EXTRA:-}" start_vllm_judge "$@"
}

wait_healthy() {  # wait_healthy <port> <pid> <log> [max_tries=180]
  for _ in $(seq 1 "${4:-180}"); do
    curl -sf "http://127.0.0.1:$1/health" >/dev/null 2>&1 && return 0
    kill -0 "$2" 2>/dev/null || { echo "server exited early:"; tail -60 "$3"; return 1; }
    sleep 10
  done
  echo "server never became healthy"; tail -60 "$3"; return 1
}

stop_server() { kill "$1" 2>/dev/null || true; wait "$1" 2>/dev/null || true; sleep 5; }
