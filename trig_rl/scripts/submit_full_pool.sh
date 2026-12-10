#!/usr/bin/env bash
# Direction 1: seed-selection offline DPO on every clean training prompt. The only recipe that has given a clean gain
# so far (+0.02 on the benchmark from the 1,050-prompt pool, no pair down); here the pool grows from 1,050 to all
# ~8,200 clean training prompts, so the trainer sees ~7x more prompts. Only calls sbatch (run it on the login node);
# GPU jobs: ask before running. Every job starts only if the one before it succeeded (afterok); every step resumes.
#   1 prompt lists (CPU): new = clean training prompts not in dpo_pool; all = every clean prompt  data/sample_dpo_prompts.py
#   2 generate seeds $SEEDS of the new prompts, judge them ($SHARDS x 1 GPU)                       scripts/slurm/diag_all_in_one.sh
#     (4 seeds, not 8: on the existing pool 4 seeds give 1.14 pairs per prompt and +0.06 best-of-N headroom,
#      8 seeds 1.72 and +0.08, so 4 seeds yield more pairs per image drawn and twice the prompts)
#   3 pairs over the old pool (8 seeds) and the new one (CPU)                                    data/make_dpo_pairs.py
#   4 DPO, 2 epochs (4 GPUs), configs/offline_dpo_full_qwen_image_21.yaml                        scripts/train_offline_dpo.sh
#   5 export the LoRAs of $CKPTS (CPU), regenerate and judge the 2,100 benchmark prompts at seed 0 with each (4 x 1 GPU),
#     compare with the trvg baseline in trig_rl/data/dpo_eval/scores and with the 1,050-prompt run (CPU)
# Usage: bash trig_rl/scripts/submit_full_pool.sh        env: SEEDS="0 1 2 3"  SHARDS=16  CKPTS="1 2"
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
F=trig_rl/data/dpo_pool_full
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
SEEDS="${SEEDS:-0 1 2 3}"; SHARDS="${SHARDS:-16}"; CKPTS="${CKPTS:-1 2}"
mkdir -p slurm_logs $F/images/qwen_image_21 $F/scores   # created up front: array tasks starting together race on mkdir
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }

P=$(cpu --time=00:10:00 --job-name=trig_full_prompts --wrap="set -e; cd $PWD; $PY trig_rl/data/sample_dpo_prompts.py \
      --per-pair 0 --drop-leaked --exclude trig_rl/data/dpo_pool/prompts.jsonl --out $F/prompts.jsonl --out-all $F/prompts_all.jsonl")
echo "prompt lists   $P"
# ~7,180 prompts x 4 seeds / 16 shards = ~1,800 images per shard x 7.9 s (generate + judge) = ~3.9 h
G=$(DIAG_IMAGES=$F/images DIAG_SCORES=$F/scores DIAG_SUBPROMPTS=trig_rl/data/train_prompts/subprompts.jsonl SKIP_ANALYZE=1 \
    sbatch --parsable --dependency=afterok:$P --array=0-$((SHARDS - 1)) --cpus-per-task=4 --mem=160G --time=08:00:00 \
      --job-name=trig_full_gen scripts/slurm/diag_all_in_one.sh qwen_image_21 $F/prompts.jsonl $SEEDS)
echo "generate+judge $G (array 0-$((SHARDS - 1)))"
B=$(cpu --dependency=afterok:$G --time=00:30:00 --job-name=trig_full_pairs --wrap="set -e; cd $PWD; $PY trig_rl/data/make_dpo_pairs.py \
      --scores 'trig_rl/data/dpo_pool/scores/qwen_image_21__criteria*.jsonl' '$F/scores/qwen_image_21__criteria*.jsonl' \
      --images trig_rl/data/dpo_pool/images/qwen_image_21 $F/images/qwen_image_21 --prompts $F/prompts_all.jsonl \
      --dtm trig_rl/data/dtm.json --multiple-of 8 --out trig_rl/data/dpo_pairs_full")
echo "pairs          $B"
# ~10,000 pairs / 8 per step = 1,250 steps per epoch x 4.7 s = 1.6 h per epoch; 2 epochs + preprocessing = ~3.5 h
S=$PWD/trig_rl/saves/trig_offline_dpo_full_qwen_image_21/checkpoints
T=$(env -u DPO_POOL sbatch --parsable --dependency=afterok:$B --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=07:00:00 \
    --job-name=trig_full_dpo trig_rl/scripts/train_offline_dpo.sh trig_rl/configs/offline_dpo_full_qwen_image_21.yaml)
X=$(cpu --dependency=afterok:$T --time=00:30:00 --job-name=trig_full_export \
    --wrap="set -e; cd $PWD; for c in $CKPTS; do $PY trig_rl/scripts/export_lora.py $S/checkpoint-\$c; done")
echo "train          $T, export $X"
deps=(); specs=()
for c in $CKPTS; do
  E=trig_rl/data/full_eval/ckpt$c; mkdir -p $E/images/qwen_image_21_lora $E/scores
  V=$(TRIG_LORA=$S/checkpoint-$c/lora_transformer.safetensors DIAG_IMAGES=$E/images DIAG_SCORES=$E/scores \
      DIAG_SUBPROMPTS=data/diag/subprompts.jsonl SKIP_ANALYZE=1 \
      sbatch --parsable --dependency=afterok:$X --array=0-3 --cpus-per-task=4 --mem=160G --time=03:00:00 \
        --job-name=trig_full_test$c scripts/slurm/diag_all_in_one.sh qwen_image_21_lora data/diag/prompts_rl_test.jsonl 0)
  echo "epoch $c test   $V (array 0-3) -> $E/scores"
  deps+=($V); specs+=("--run 'full pool ep$c=$E/scores/*.jsonl'")
done
C=$(cpu --dependency=afterok:$(IFS=:; echo "${deps[*]}") --time=00:30:00 --job-name=trig_full_compare \
    --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base 'trig_rl/data/dpo_eval/scores/*.jsonl' ${specs[*]} \
      --run '1,050-prompt pool ep2=trig_rl/data/dpo_eval/ckpt2/scores/*.jsonl' --per-pair --json trig_rl/data/full_eval/summary.json")
echo "compare        $C -> slurm_logs/trig_full_compare_$C.out"
