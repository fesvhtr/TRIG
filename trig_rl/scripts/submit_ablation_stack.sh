#!/usr/bin/env bash
# Two checks on the full-pool seed DPO result. Only calls sbatch (run on the login node); GPU jobs: ask before running.
# Every job starts only if the one before it succeeded (afterok); every step resumes.
#   A  relation-rule ablation: same pool, pair count (10,200) and recipe as submit_full_pool.sh, pairs chosen by
#      RULE=mean (plain mean of the two scores) or RULE=pareto (dominance with the margin, no DTM relations), 2 epochs,
#      epoch 2 on the benchmark, compared with the relation-rule run in trig_rl/data/full_eval/ckpt2 and with every
#      ablation arm already scored.
#   B  rewrite + LoRA: rewrite the 2,100 benchmark prompts (rewriter sees only the prompt; the judge keeps the original
#      prompt), then base model + rewrite and iterative-DPO round-2 LoRA + rewrite, compared with base and LoRA alone.
# Usage: bash trig_rl/scripts/submit_ablation_stack.sh        env: RUN="A B", RULE=mean|pareto
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
PY=/dpc/kuin0164/zsc/venv/ff/bin/python; RUN="${RUN:-A B}"; RULE="${RULE:-mean}"; BASE='trig_rl/data/dpo_eval/scores/*.jsonl'
mkdir -p slurm_logs
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }
bench() {  # bench <dependency job> <job name> <model alias> <out dir>   (env TRIG_LORA / DIAG_GEN_PROMPTS pass through)
  mkdir -p "$4/images/$3" "$4/scores"
  DIAG_IMAGES=$4/images DIAG_SCORES=$4/scores DIAG_SUBPROMPTS=data/diag/subprompts.jsonl SKIP_ANALYZE=1 \
    sbatch --parsable --dependency=afterok:$1 --array=0-3 --cpus-per-task=4 --mem=160G --time=03:00:00 \
      --job-name=$2 scripts/slurm/diag_all_in_one.sh $3 data/diag/prompts_rl_test.jsonl 0
}

if [[ " $RUN " == *" A "* ]]; then
  F=trig_rl/data/dpo_pool_full; S=$PWD/trig_rl/saves/trig_offline_dpo_full_${RULE}_qwen_image_21/checkpoints
  B=$(cpu --time=00:30:00 --job-name=trig_abl_pairs --wrap="set -e; cd $PWD; $PY trig_rl/data/make_dpo_pairs.py --rule $RULE --max-pairs 10200 \
        --scores 'trig_rl/data/dpo_pool/scores/qwen_image_21__criteria*.jsonl' '$F/scores/qwen_image_21__criteria*.jsonl' \
        --images trig_rl/data/dpo_pool/images/qwen_image_21 $F/images/qwen_image_21 --prompts $F/prompts_all.jsonl \
        --dtm trig_rl/data/dtm.json --multiple-of 8 --out trig_rl/data/dpo_pairs_full_$RULE")
  T=$(env -u DPO_POOL sbatch --parsable --dependency=afterok:$B --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=07:00:00 \
      --job-name=trig_abl_dpo trig_rl/scripts/train_offline_dpo.sh trig_rl/configs/offline_dpo_full_${RULE}_qwen_image_21.yaml)
  X=$(cpu --dependency=afterok:$T --time=00:30:00 --job-name=trig_abl_export --wrap="set -e; cd $PWD; $PY trig_rl/scripts/export_lora.py $S/checkpoint-2")
  E=trig_rl/data/ablation_eval/${RULE}_ckpt2; ARMS=""
  for r in mean pareto; do [[ $r == "$RULE" || -d trig_rl/data/ablation_eval/${r}_ckpt2/scores ]] && ARMS+=" --run '$r rule ep2=trig_rl/data/ablation_eval/${r}_ckpt2/scores/*.jsonl'"; done
  V=$(TRIG_LORA=$S/checkpoint-2/lora_transformer.safetensors bench $X trig_abl_test qwen_image_21_lora $E)
  C=$(cpu --dependency=afterok:$V --time=00:30:00 --job-name=trig_abl_compare --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base '$BASE' \
        --run 'relation rule ep2=trig_rl/data/full_eval/ckpt2/scores/*.jsonl'$ARMS --per-pair --json trig_rl/data/ablation_eval/summary.json")
  echo "A: pairs $B, train $T, export $X, test $V (array 0-3), compare $C -> slurm_logs/trig_abl_compare_$C.out"
fi

if [[ " $RUN " == *" B "* ]]; then
  W=trig_rl/data/stack_eval; L=$PWD/trig_rl/saves/trig_iter_dpo_r2_qwen_image_21/checkpoints/checkpoint-2/lora_transformer.safetensors
  mkdir -p $W; [[ -s $L ]] || { echo "missing $L"; exit 1; }
  R=$(sbatch --parsable --job-name=trig_stack_rewrite trig_rl/scripts/rewrite_prompts.sh data/diag/prompts_rl_test.jsonl $W/prompts_rewrite.jsonl)
  V1=$(DIAG_GEN_PROMPTS=$W/prompts_rewrite.jsonl bench $R trig_stack_base qwen_image_21 $W/base_rewrite)
  V2=$(DIAG_GEN_PROMPTS=$W/prompts_rewrite.jsonl TRIG_LORA=$L bench $R trig_stack_lora qwen_image_21_lora $W/lora_rewrite)
  C=$(cpu --dependency=afterok:$V1:$V2 --time=00:30:00 --job-name=trig_stack_compare --wrap="set -e; cd $PWD; $PY trig_rl/scripts/compare_scores.py --base '$BASE' \
        --run 'LoRA r2=trig_rl/data/iter_eval/r2_ckpt2/scores/*.jsonl' --run 'rewrite=$W/base_rewrite/scores/*.jsonl' \
        --run 'LoRA r2 + rewrite=$W/lora_rewrite/scores/*.jsonl' --per-pair --json $W/summary.json")
  echo "B: rewrite $R, base+rewrite $V1, LoRA+rewrite $V2 (arrays 0-3), compare $C -> slurm_logs/trig_stack_compare_$C.out"
fi
