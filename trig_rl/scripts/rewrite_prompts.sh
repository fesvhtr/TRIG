#!/usr/bin/env bash
# Rewrite generation prompts with the judge model (TRIG_JUDGE, text only, served by vLLM) -> trig_rl/data/rewrite_prompts.py.
# Usage: sbatch trig_rl/scripts/rewrite_prompts.sh [prompts.jsonl] [out.jsonl]   (resumable; GPU job: ask before submitting)
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --job-name=trig_rewrite
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source /dpc/kuin0164/zsc/TRIG/scripts/slurm/lib.sh
PROMPTS="${1:-trig_rl/data/dpo_pool_cfg/prompts.jsonl}"; OUT="${2:-trig_rl/data/dpo_pool_rewrite/prompts.jsonl}"
judge_env   # TRIG_JUDGE=qwen4 | qwen38 picks the rewriter model
PORT=$(free_port); LOG="slurm_logs/vllm_qwen_${SLURM_JOB_ID}.log"
start_judge "$PORT" "$LOG"; trap 'stop_server $SERVER_PID' EXIT
wait_healthy "$PORT" "$SERVER_PID" "$LOG"
TRIG_JUDGE_ENDPOINT="http://127.0.0.1:${PORT}/v1/" TRIG_JUDGE_MODEL="$JUDGE" \
  python trig_rl/data/rewrite_prompts.py --prompts "$PROMPTS" --out "$OUT" ${REWRITE_ARGS:-}
