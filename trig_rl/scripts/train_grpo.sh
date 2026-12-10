#!/usr/bin/env bash
# One node, N GPUs. JUDGE_MODE=shared (default): the Qwen3.8-27B judge (vLLM, venv/vllm) is split over all N GPUs
# (tensor parallel, JUDGE_GPU_UTIL of each card, about 13 GiB of weights per card at N=4) and all N GPUs train
# with Flow-Factory (venv/ff): set num_processes: N in the config. JUDGE_MODE=dedicated: GPU 0 serves the judge
# alone and GPUs 1..N-1 train (num_processes: N-1).
# Large multi-GPU job: ask before submitting.   Usage: sbatch --gres=gpu:4 trig_rl/scripts/train_grpo.sh [config.yaml]
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --mem=280G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_grpo
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source /dpc/kuin0164/zsc/TRIG/scripts/slurm/lib.sh
CONFIG="${1:-trig_rl/configs/grpo_qwen_image_21_trig.yaml}"; JUDGE="${JUDGE:-$(qwen_27b_dir)}"
if [[ "${JUDGE_MODE:-shared}" != none ]]; then   # none: the config's rewards need no judge (pipeline check)
NGPU=$(nvidia-smi -L | wc -l); PORT=$(free_port); LOG="slurm_logs/qwen_judge_${SLURM_JOB_ID}.log"
if [[ "${JUDGE_MODE:-shared}" == shared ]]; then
  JUDGE_GPUS="$(seq -s, 0 $((NGPU - 1)))"; TRAIN_GPUS="$JUDGE_GPUS"
  export VLLM_GPU_UTIL="${JUDGE_GPU_UTIL:-0.16}" VLLM_JUDGE_EXTRA="--tensor-parallel-size $NGPU --max-num-seqs ${JUDGE_MAX_SEQS:-256}"   # the 16% share holds ~450 state blocks, vLLM defaults to 1024 sequences
else
  JUDGE_GPUS=0; TRAIN_GPUS="$(seq -s, 1 $((NGPU - 1)))"; export VLLM_JUDGE_EXTRA=""
fi
echo "judge on GPUs $JUDGE_GPUS (share ${VLLM_GPU_UTIL:-0.90}), training on GPUs $TRAIN_GPUS"
# vLLM's custom all-reduce cannot share expandable-segment memory between its workers (CUDA-graph capture
# dies with 'invalid argument'), so the judge runs without it; training keeps it.
( trig_env vllm; [[ "${JUDGE_MODE:-shared}" == shared ]] && unset PYTORCH_CUDA_ALLOC_CONF
  CUDA_VISIBLE_DEVICES="$JUDGE_GPUS" start_qwen_judge "$JUDGE" "$PORT" "$LOG"; wait "$SERVER_PID" ) &
JOB=$!; trap 'kill $JOB 2>/dev/null || true' EXIT
for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && break; kill -0 $JOB 2>/dev/null || { echo "judge died"; tail -40 "$LOG"; exit 1; }; sleep 10; done
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null || { echo "judge never healthy"; exit 1; }
export TRIG_JUDGE_ENDPOINT="http://127.0.0.1:${PORT}/v1/" TRIG_JUDGE_MODEL="$JUDGE"
fi
trig_env ff
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:-$CUDA_VISIBLE_DEVICES}" ff-train "$CONFIG"
