#!/usr/bin/env bash
# Direction 2: switch distillation. Rewrite distillation (submit_rewrite_train.sh) failed on the benchmark: rewrite images
# differ from the model's own images in overall look, so DPO learnt to tell them apart (implicit accuracy 0.88 in
# epoch 1) and SFT shifted the whole model (TA-S +0.08 but IQ-R -0.05, overall 0.00). Here the candidate images keep
# the model's own look: the first K of 40 denoising steps are conditioned on the Qwen3.8-27B rewrite (layout and
# content), the rest on the original prompt (trig/models: QwenImage21Model.generate_switch), from the same initial noise
# as the original-prompt image of that seed. K=10 switches at sigma 0.85, K=20 at 0.66 (shifted 1024px grid).
# Pairs only within a seed (chosen and rejected share the noise) and, on top of the relation rule, the candidate must
# not lose IQ-R or IQ-A, which every image is judged on as well (guard). Same trainer configs as the rewrite arms.
# Only calls sbatch (run it on the login node); GPU jobs: ask before running. afterok chain; every step resumes.
#   1 guard prompt list (CPU)                                                     data/make_rewrite_data.py guard-prompts
#   2 per K: switch images seeds 0-3 of the 1,034 clean pool prompts, judged on their pair (4 x 1 GPU),
#     then judged on IQ-R / IQ-A (4 x 1 GPU)                                     scripts/slurm/diag_all_in_one.sh
#   3 the original pool judged on IQ-R / IQ-A (4 x 1 GPU, once; skipped when done)
#   4 DPO pairs + SFT targets (CPU)                                               data/make_rewrite_data.py build
#   5 per arm: train (4 GPUs), export $CKPTS (CPU), benchmark at seed 0 (4 x 1 GPU each), compare (CPU)
# Usage: bash trig_rl/scripts/submit_switch_train.sh       env: SWITCH_STEPS="10 20"  ARMS="dpo sft"  CKPTS="2 4"
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
RW=trig_rl/data/dpo_pool_rewrite
W=trig_rl/data/dpo_pool_switch
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
SUB=trig_rl/data/train_prompts/subprompts.jsonl
SWITCH_STEPS="${SWITCH_STEPS:-10 20}"; ARMS="${ARMS:-dpo sft}"; CKPTS="${CKPTS:-2 4}"
for f in $RW/pool_prompts.jsonl $RW/prompts.jsonl; do [[ -s $f ]] || { echo "missing $f (see submit_rewrite_train.sh)"; exit 1; }; done
mkdir -p slurm_logs trig_rl/data/dpo_pool/scores_guard
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }
judge_guard() {  # judge_guard <dependency> <pool root> <generator alias> -> job id
  DIAG_IMAGES=$2/images DIAG_SCORES=$2/scores_guard DIAG_SUBPROMPTS=$SUB SKIP_GEN=1 SKIP_ANALYZE=1 \
    sbatch --parsable ${1:+--dependency=afterok:$1} --array=0-3 --cpus-per-task=4 --mem=160G --time=01:30:00 \
      --job-name=trig_switch_guard scripts/slurm/diag_all_in_one.sh $3 $W/guard_prompts.jsonl
}

P=$(cpu --time=00:10:00 --job-name=trig_switch_prompts --wrap="set -e; cd $PWD; $PY trig_rl/data/make_rewrite_data.py guard-prompts \
      --prompts $RW/pool_prompts.jsonl --dims IQ-R IQ-A --out $W/guard_prompts.jsonl")
echo "guard prompts  $P"
deps=(); roots=()
for k in $SWITCH_STEPS; do
  R=$W/k$k; mkdir -p $R/images/qwen_image_21 $R/scores $R/scores_guard; roots+=($R)
  # 1,034 prompts x 4 seeds / 4 shards x 7.9 s (generate + judge) = ~2.3 h, plus the second text encoding per batch
  G=$(DIAG_IMAGES=$R/images DIAG_SCORES=$R/scores DIAG_SUBPROMPTS=$SUB SKIP_ANALYZE=1 \
      DIAG_GEN_ARGS="--first-prompts $RW/prompts.jsonl --switch-step $k" \
      sbatch --parsable --array=0-3 --cpus-per-task=4 --mem=160G --time=04:30:00 \
        --job-name=trig_switch_k$k scripts/slurm/diag_all_in_one.sh qwen_image_21 $RW/pool_prompts.jsonl 0 1 2 3)
  J=$(judge_guard $G:$P $R qwen_image_21)
  echo "K=$k          generate+judge $G, guard $J (arrays 0-3) -> $R"
  deps+=($J)
done
# the original pool's guard scores are shared by every K and later runs: judge them only while some are missing
n_guard=$(cat trig_rl/data/dpo_pool/scores_guard/qwen_image_21__criteria*.jsonl 2>/dev/null | grep -c '"score": [0-9]' || true)
if (( n_guard < 16000 )); then   # 1,034 prompts x 8 seeds x 2 dims = 16,544 rows
  O=$(judge_guard $P trig_rl/data/dpo_pool qwen_image_21); deps+=($O)
  echo "original guard $O (array 0-3) -> trig_rl/data/dpo_pool/scores_guard"
fi
B=$(cpu --dependency=afterok:$(IFS=:; echo "${deps[*]}") --time=00:30:00 --job-name=trig_switch_data \
    --wrap="set -e; cd $PWD; $PY trig_rl/data/make_rewrite_data.py build --dtm trig_rl/data/dtm.json --cand-roots ${roots[*]} \
      --same-seed --guard-dims IQ-R IQ-A --out-dpo trig_rl/data/switch_dpo --out-sft trig_rl/data/switch_sft")
echo "build data     $B"

for arm in $ARMS; do
  S=$PWD/trig_rl/saves/trig_switch_${arm}_qwen_image_21/checkpoints
  T=$(env -u DPO_POOL sbatch --parsable --dependency=afterok:$B --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=04:00:00 \
      --job-name=trig_switch_$arm trig_rl/scripts/train_offline_dpo.sh trig_rl/configs/switch_${arm}_qwen_image_21.yaml)
  X=$(cpu --dependency=afterok:$T --time=00:30:00 --job-name=trig_switch_${arm}_export \
      --wrap="set -e; cd $PWD; for c in $CKPTS; do $PY trig_rl/scripts/export_lora.py $S/checkpoint-\$c; done")
  echo "$arm train      $T, export $X"
  vdeps=(); specs=()
  for c in $CKPTS; do
    E=trig_rl/data/switch_eval/${arm}_ckpt$c; mkdir -p $E/images/qwen_image_21_lora $E/scores
    V=$(TRIG_LORA=$S/checkpoint-$c/lora_transformer.safetensors DIAG_IMAGES=$E/images DIAG_SCORES=$E/scores \
        DIAG_SUBPROMPTS=data/diag/subprompts.jsonl SKIP_ANALYZE=1 \
        sbatch --parsable --dependency=afterok:$X --array=0-3 --cpus-per-task=4 --mem=160G --time=03:00:00 \
          --job-name=trig_switch_${arm}_test$c scripts/slurm/diag_all_in_one.sh qwen_image_21_lora data/diag/prompts_rl_test.jsonl 0)
    echo "$arm epoch $c test $V (array 0-3) -> $E/scores"
    vdeps+=($V); specs+=("--run 'switch $arm ep$c=$E/scores/*.jsonl'")
  done
  C=$(cpu --dependency=afterok:$(IFS=:; echo "${vdeps[*]}") --time=00:30:00 --job-name=trig_switch_${arm}_compare \
      --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base 'trig_rl/data/dpo_eval/scores/*.jsonl' ${specs[*]} \
        --run 'rewrite $arm ep4=trig_rl/data/rewrite_eval/${arm}_ckpt4/scores/*.jsonl' \
        --run 'seed DPO ep2=trig_rl/data/dpo_eval/ckpt2/scores/*.jsonl' --per-pair --json trig_rl/data/switch_eval/${arm}_summary.json")
  echo "$arm compare    $C -> slurm_logs/trig_switch_${arm}_compare_$C.out"
done
