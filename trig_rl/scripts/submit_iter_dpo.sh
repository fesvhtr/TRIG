#!/usr/bin/env bash
# Iterative DPO, round 2. Round 1 (submit_full_pool.sh, checkpoint-2: +0.03 on the benchmark) learnt from base-model
# images; a train-set check showed DPO fits its pairs (implicit accuracy up to 0.93) while the model's own samples
# barely move, and selection among base-model samples caps one round near best-of-N (+0.06 for that pool). Here the
# round-1 model draws new images of the same training prompts, the judge pairs them, and the same LoRA keeps training
# on these on-policy pairs (configs/iter_dpo_r2_qwen_image_21.yaml; reference = the base model, see there).
# Control (CONTROL=1): the round-1 LoRA trained 2 more epochs on the round-1 pairs, the same number of extra steps,
# so the difference is the on-policy data and not more training. Only calls sbatch (run it on the login node);
# GPU jobs: ask before running. afterok chain; every step resumes.
#   1 round-1 LoRA images, seeds $SEEDS of the 8,216 clean training prompts, judged ($SHARDS x 1 GPU)
#   2 pairs from those images only (CPU)                                                     data/make_dpo_pairs.py
#   3 train $CONFIG (4 GPUs), export $CKPTS (CPU), benchmark at seed 0 (4 x 1 GPU each)
#   4 control: train, export, benchmark (starts at once: it needs no new images)
#   5 compare with the trvg baseline, round 1 and the control (CPU)
# Usage: bash trig_rl/scripts/submit_iter_dpo.sh
#   env: SEEDS="10 11 12 13" (unused by round 1, so no image shares its noise with a round-1 training image)
#        SHARDS=20  CKPTS="1 2"  CONTROL=1  PREV=<round-1 checkpoint dir>  CONFIG=<round-2 config>  TAG=r2
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
TAG="${TAG:-r2}"
PREV="${PREV:-$PWD/trig_rl/saves/trig_offline_dpo_full_qwen_image_21/checkpoints/checkpoint-2}"
CONFIG="${CONFIG:-trig_rl/configs/iter_dpo_${TAG}_qwen_image_21.yaml}"
CONTROL_CONFIG=trig_rl/configs/offline_dpo_full_cont_qwen_image_21.yaml
PROMPTS=trig_rl/data/dpo_pool_full/prompts_all.jsonl      # every clean training prompt (8,216)
R=trig_rl/data/iter_pool_$TAG
PAIRS=trig_rl/data/iter_pairs_$TAG
SEEDS="${SEEDS:-10 11 12 13}"; SHARDS="${SHARDS:-20}"; CKPTS="${CKPTS:-1 2}"; CONTROL="${CONTROL:-1}"
for f in $PREV/adapter_model.safetensors $PREV/lora_transformer.safetensors $PROMPTS $CONFIG; do
  [[ -s $f ]] || { echo "missing $f"; exit 1; }
done
# the config must resume from the LoRA the images are drawn with
grep -q "resume_path: \"$PREV\"" $CONFIG || { echo "$CONFIG does not resume from $PREV"; exit 1; }
mkdir -p slurm_logs $R/images/qwen_image_21_lora $R/scores   # up front: array tasks starting together race on mkdir
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }
# bench <dependency> <name> <lora file> <out dir> -> job id: the 2,100 benchmark prompts at seed 0, judged
bench() {
  mkdir -p $4/images/qwen_image_21_lora $4/scores
  TRIG_LORA=$3 DIAG_IMAGES=$4/images DIAG_SCORES=$4/scores DIAG_SUBPROMPTS=data/diag/subprompts.jsonl SKIP_ANALYZE=1 \
    sbatch --parsable --dependency=afterok:$1 --array=0-3 --cpus-per-task=4 --mem=160G --time=03:00:00 \
      --job-name=$2 scripts/slurm/diag_all_in_one.sh qwen_image_21_lora data/diag/prompts_rl_test.jsonl 0
}

# 8,216 prompts x 4 seeds / 20 shards = ~1,640 images per shard x 7.9 s (LoRA generation) = ~3.6 h, plus loading and
# judging (~0.4 h)
G=$(TRIG_LORA=$PREV/lora_transformer.safetensors DIAG_IMAGES=$R/images DIAG_SCORES=$R/scores \
    DIAG_SUBPROMPTS=trig_rl/data/train_prompts/subprompts.jsonl SKIP_ANALYZE=1 \
    sbatch --parsable --array=0-$((SHARDS - 1)) --cpus-per-task=4 --mem=160G --time=07:00:00 \
      --job-name=trig_iter_${TAG}_gen scripts/slurm/diag_all_in_one.sh qwen_image_21_lora $PROMPTS $SEEDS)
echo "generate+judge $G (array 0-$((SHARDS - 1))) -> $R"
B=$(cpu --dependency=afterok:$G --time=00:30:00 --job-name=trig_iter_${TAG}_pairs --wrap="set -e; cd $PWD; \
      $PY trig_rl/data/make_dpo_pairs.py --scores '$R/scores/qwen_image_21_lora__criteria*.jsonl' \
        --images $R/images/qwen_image_21_lora --prompts $PROMPTS --dtm trig_rl/data/dtm.json --multiple-of 8 --out $PAIRS; \
      n=\$(wc -l < $PAIRS/train.jsonl); echo \"\$n pairs\"; [ \$n -ge 2000 ] || { echo 'too few pairs, not training'; exit 1; }")
echo "pairs          $B -> $PAIRS"
# ~10,000 pairs / 8 per step x 4.7 s = 1.6 h per epoch; 2 epochs + preprocessing = ~3.6 h
S=$PWD/trig_rl/saves/trig_iter_dpo_${TAG}_qwen_image_21/checkpoints
T=$(env -u DPO_POOL sbatch --parsable --dependency=afterok:$B --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=07:00:00 \
    --job-name=trig_iter_${TAG}_dpo trig_rl/scripts/train_offline_dpo.sh $CONFIG)
X=$(cpu --dependency=afterok:$T --time=00:30:00 --job-name=trig_iter_${TAG}_export \
    --wrap="set -e; cd $PWD; for c in $CKPTS; do $PY trig_rl/scripts/export_lora.py $S/checkpoint-\$c; done")
echo "train          $T, export $X"
deps=(); specs=()
for c in $CKPTS; do
  E=trig_rl/data/iter_eval/${TAG}_ckpt$c
  V=$(bench $X trig_iter_${TAG}_test$c $S/checkpoint-$c/lora_transformer.safetensors $E)
  echo "round 2 epoch $c test $V (array 0-3) -> $E/scores"
  deps+=($V); specs+=("--run 'round 2 ep$c=$E/scores/*.jsonl'")
done

if [[ $CONTROL == 1 ]]; then
  SC=$PWD/trig_rl/saves/trig_offline_dpo_full_cont_qwen_image_21/checkpoints
  TC=$(env -u DPO_POOL sbatch --parsable --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=07:00:00 \
       --job-name=trig_iter_cont_dpo trig_rl/scripts/train_offline_dpo.sh $CONTROL_CONFIG)
  XC=$(cpu --dependency=afterok:$TC --time=00:30:00 --job-name=trig_iter_cont_export \
       --wrap="set -e; cd $PWD; for c in $CKPTS; do $PY trig_rl/scripts/export_lora.py $SC/checkpoint-\$c; done")
  echo "control train  $TC, export $XC"
  for c in $CKPTS; do
    E=trig_rl/data/iter_eval/cont_ckpt$c
    V=$(bench $XC trig_iter_cont_test$c $SC/checkpoint-$c/lora_transformer.safetensors $E)
    echo "control epoch $((c + 2)) test $V (array 0-3) -> $E/scores"
    deps+=($V); specs+=("--run 'round 1 ep$((c + 2)) (control)=$E/scores/*.jsonl'")
  done
fi

C=$(cpu --dependency=afterok:$(IFS=:; echo "${deps[*]}") --time=00:30:00 --job-name=trig_iter_${TAG}_compare \
    --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base 'trig_rl/data/dpo_eval/scores/*.jsonl' \
      --run 'round 1 ep2=trig_rl/data/full_eval/ckpt2/scores/*.jsonl' ${specs[*]} \
      --per-pair --json trig_rl/data/iter_eval/${TAG}_summary.json")
echo "compare        $C -> slurm_logs/trig_iter_${TAG}_compare_$C.out"
