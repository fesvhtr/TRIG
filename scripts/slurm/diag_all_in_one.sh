#!/usr/bin/env bash
# One allocation, one GPU, up to three stages in sequence, each in its own environment:
#   1. generate images (venv/trvg)    2. Qwen3.8-27B judge, chosen protocols (venv/jev)    3. analyse (venv/trvg)
# Usage: sbatch [--array=0-N] scripts/slurm/diag_all_in_one.sh <gen_alias> <prompts.jsonl> [seeds...]
#   A Slurm array shards the prompt file across tasks (every N-th prompt); score files get a .shardIofN suffix.
#   env: DIAG_BATCH=8  DIAG_PROTOCOLS="criteria v0"  DIAG_MAX_SIDE=448  DIAG_SUBPROMPTS=data/diag/subprompts.jsonl
#        DIAG_IMAGES=data/diag/images  DIAG_SCORES=data/diag/scores  (output roots; analysis reads the defaults)
#        DIAG_GEN_ARGS="--cfg 4"  (extra generate_seeds.py arguments)
#        SKIP_GEN=1 / SKIP_QWEN=1 / SKIP_ANALYZE=1 to skip stages. Every stage is resumable.
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_diag_all
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%A_%a.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%A_%a.err
set -euo pipefail
source /dpc/kuin0164/zsc/TRIG/scripts/slurm/lib.sh
GEN="${1:-qwen_image_21}"; PROMPTS="${2:-data/diag/prompts_sub.jsonl}"; shift 2 || true
SEEDS=("$@"); [[ ${#SEEDS[@]} -eq 0 ]] && SEEDS=(0 1 2 3)
SHARD="${DIAG_SHARD:-${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}}"   # DIAG_SHARD=i/n reruns one shard outside its array
stage() { echo; echo "================ [$(date +%H:%M:%S)] $* ================"; }

if [[ "${SKIP_GEN:-0}" != "1" ]]; then
  stage "generate $GEN prompts=$PROMPTS shard=$SHARD seeds=${SEEDS[*]} batch=${DIAG_BATCH:-8}"
  ( trig_env trvg
    python scripts/diag/generate_seeds.py --model "$GEN" --prompts "$PROMPTS" --seeds "${SEEDS[@]}" --shard "$SHARD" --batch-size "${DIAG_BATCH:-8}" --out "${DIAG_IMAGES:-data/diag/images}" ${DIAG_GEN_ARGS:-} )
fi
if [[ "${SKIP_QWEN:-0}" != "1" ]]; then
  JUDGE="${JUDGE:-$(qwen_27b_dir)}"
  stage "judge $JUDGE protocols=${DIAG_PROTOCOLS:-criteria}"
  ( trig_env jev; PORT=$(free_port); LOG="slurm_logs/vllm_qwen_${SLURM_JOB_ID}.log"
    start_qwen_judge "$JUDGE" "$PORT" "$LOG"; trap 'stop_server $SERVER_PID' EXIT
    wait_healthy "$PORT" "$SERVER_PID" "$LOG"
    TRIG_JUDGE_ENDPOINT="http://127.0.0.1:${PORT}/v1/" TRIG_JUDGE_MODEL="$JUDGE" \
      python scripts/diag/judge_protocols.py --model "$GEN" --prompts "$PROMPTS" --shard "$SHARD" --images "${DIAG_IMAGES:-data/diag/images}" --out "${DIAG_SCORES:-data/diag/scores}" --protocols ${DIAG_PROTOCOLS:-criteria} --workers 32 --max-side "${DIAG_MAX_SIDE:-448}" ${DIAG_SUBPROMPTS:+--subprompts "$DIAG_SUBPROMPTS"} )
fi
if [[ "${SKIP_ANALYZE:-0}" != "1" ]]; then
  stage "analyze (partial while other shards run)"
  ( trig_env trvg; python scripts/diag/analyze.py --model "$GEN" ) || true
fi
