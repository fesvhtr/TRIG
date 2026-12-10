#!/usr/bin/env bash
# DTM-aware rewriting, three arms on the 2,100 test prompts (base model, seed 0, judge and rewriter = TRIG_JUDGE, default qwen4):
#   generic   the rewriter sees only the prompt
#   pair      + the two dimensions the prompt is evaluated on
#   relation  + how the two interact for this generator, from a DTM rebuilt on the judge's own scores of data/diag/images
# Only calls sbatch (run on the login node). GPU jobs: ask before running. Every stage is resumable; rerun to continue.
#   bash trig_rl/scripts/submit_dtm_rewrite.sh
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
W=trig_rl/data/dtm_rewrite; Q=trig_rl/data/qwen4_check; TEST=data/diag/prompts_rl_test.jsonl; DTM=trig_rl/data/dtm_qwen4.json
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
mkdir -p slurm_logs $W/dtm_scores; for m in generic pair relation; do mkdir -p $W/$m/images $W/$m/scores; done   # before the arrays start
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G --time=00:30:00 \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }

# DTM under this judge: score the diagnostic images (8,300 prompts), then classify the 21 pairs
S=$(SKIP_GEN=1 SKIP_ANALYZE=1 JUDGE_HEALTH_TRIES=360 DIAG_SCORES=$W/dtm_scores DIAG_SUBPROMPTS=data/diag/subprompts.jsonl \
    sbatch --parsable --array=0-0 --cpus-per-task=4 --mem=240G --time=01:30:00 --job-name=trig_dtmrw_diag \
    scripts/slurm/diag_all_in_one.sh qwen_image_21 data/diag/prompts_full.jsonl 0)
D=$(cpu --dependency=afterok:$S --job-name=trig_dtmrw_dtm --wrap="cd $PWD && $PY trig_rl/relations/build_dtm.py --scores '$W/dtm_scores/qwen_image_21__criteria*.jsonl' --seed 0 --out $DTM")

for m in generic pair relation; do
  dep=(); extra="--mode $m"
  if [[ $m == relation ]]; then dep=(--dependency=afterok:$D); extra="$extra --dtm $DTM"; fi
  R=$(REWRITE_ARGS="$extra" sbatch --parsable "${dep[@]}" --mem=240G --time=01:30:00 --job-name=trig_dtmrw_rw_$m \
      trig_rl/scripts/rewrite_prompts.sh $TEST $W/prompts_$m.jsonl)
  V=$(DIAG_GEN_PROMPTS=$W/prompts_$m.jsonl DIAG_IMAGES=$W/$m/images DIAG_SCORES=$W/$m/scores DIAG_SUBPROMPTS=data/diag/subprompts.jsonl \
      SKIP_ANALYZE=1 JUDGE_HEALTH_TRIES=360 sbatch --parsable --dependency=afterok:$R --array=0-3 --cpus-per-task=4 --mem=240G \
      --time=03:00:00 --job-name=trig_dtmrw_$m scripts/slurm/diag_all_in_one.sh qwen_image_21 $TEST 0)
  echo "$m: rewrite $R, benchmark $V (array 0-3)"; ALL="${ALL:+$ALL:}$V"
done
runs="--run 'generic=$W/generic/scores/*.jsonl' --run 'pair=$W/pair/scores/*.jsonl' --run 'relation=$W/relation/scores/*.jsonl'"
C=$(cpu --dependency=afterok:$ALL --job-name=trig_dtmrw_compare --wrap="set -e; cd $PWD
  echo '######## against the base model (no rewrite)'
  $PY trig_rl/scripts/compare_scores.py --base '$Q/baseline/scores/*.jsonl' --run 'rewrite by qwen38=$Q/base_rewrite/scores/*.jsonl' $runs --per-pair --json $W/summary.json
  echo; echo '######## against the generic rewrite'
  $PY trig_rl/scripts/compare_scores.py --base '$W/generic/scores/*.jsonl' --run 'pair=$W/pair/scores/*.jsonl' --run 'relation=$W/relation/scores/*.jsonl' --per-pair --json $W/summary_vs_generic.json
  echo; echo '######## relation against pair'
  $PY trig_rl/scripts/compare_scores.py --base '$W/pair/scores/*.jsonl' --run 'relation=$W/relation/scores/*.jsonl' --per-pair --json $W/summary_relation_vs_pair.json")
echo "diag scores $S, dtm $D -> $DTM, compare $C -> slurm_logs/trig_dtmrw_compare_$C.out"
