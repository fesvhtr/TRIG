#!/usr/bin/env bash
# Train-set check: do the trained LoRAs reach on their own training prompts what they miss on the benchmark?
# Each LoRA regenerates the 1,034 clean pool prompts at seed 0 and is judged against the original prompts and
# training sub-prompts; a CPU job then pairs every image with the pool's own seed-0 image (same trvg environment,
# job 1719403) and, as the reference, with the rewrite image of the same seed.
#   large gain here, small on the benchmark -> the training does not generalise: more prompts (dpo_pool_full)
#   small gain here too                     -> the training does not fit the signal: change the signal or the trainer
# Only calls sbatch (run it on the login node); GPU jobs: ask before running.
# Usage: bash trig_rl/scripts/submit_train_check.sh        env: RUNS="seed_dpo_ep2 rewrite_dpo_ep4 rewrite_sft_ep4"
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
PROMPTS=trig_rl/data/dpo_pool_rewrite/pool_prompts.jsonl
OUT=trig_rl/data/train_check
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
S=$PWD/trig_rl/saves
declare -A LORA=(
  [seed_dpo_ep2]=$S/trig_offline_dpo_qwen_image_21/checkpoints/checkpoint-2/lora_transformer.safetensors
  [rewrite_dpo_ep4]=$S/trig_rewrite_dpo_qwen_image_21/checkpoints/checkpoint-4/lora_transformer.safetensors
  [rewrite_sft_ep4]=$S/trig_rewrite_sft_qwen_image_21/checkpoints/checkpoint-4/lora_transformer.safetensors
)
RUNS="${RUNS:-seed_dpo_ep2 rewrite_dpo_ep4 rewrite_sft_ep4}"
[[ -s $PROMPTS ]] || { echo "missing $PROMPTS"; exit 1; }
mkdir -p slurm_logs

deps=(); specs=()
for r in $RUNS; do
  [[ -s ${LORA[$r]} ]] || { echo "missing LoRA for $r: ${LORA[$r]}"; exit 1; }
  mkdir -p $OUT/$r/images/qwen_image_21_lora $OUT/$r/scores
  # 1,034 prompts / 4 shards x 7.9 s per image (generate + judge) = 34 min, plus model and vLLM start
  J=$(TRIG_LORA=${LORA[$r]} DIAG_IMAGES=$OUT/$r/images DIAG_SCORES=$OUT/$r/scores \
      DIAG_SUBPROMPTS=trig_rl/data/train_prompts/subprompts.jsonl SKIP_ANALYZE=1 \
      sbatch --parsable --array=0-3 --cpus-per-task=4 --mem=160G --time=01:30:00 \
        --job-name=trig_check_$r scripts/slurm/diag_all_in_one.sh qwen_image_21_lora $PROMPTS 0)
  echo "$r: $J (array 0-3) -> $OUT/$r/scores"
  deps+=($J); specs+=("--run '$r=$OUT/$r/scores/*.jsonl'")
done
C=$(sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=16G --time=00:30:00 \
    --dependency=afterok:$(IFS=:; echo "${deps[*]}") --job-name=trig_check_compare \
    --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err \
    --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base 'trig_rl/data/dpo_pool/scores/qwen_image_21__criteria*.jsonl' \
      --seed 0 --prompts $PROMPTS ${specs[*]} --run 'rewrite prompt (inference)=trig_rl/data/dpo_pool_rewrite/scores/*.jsonl' \
      --per-pair --json $OUT/summary.json")
echo "compare: $C -> slurm_logs/trig_check_compare_$C.out"
