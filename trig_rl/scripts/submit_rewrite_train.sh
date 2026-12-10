#!/usr/bin/env bash
# Rewrite distillation, the whole chain. Only calls sbatch (run it on the login node); GPU jobs: ask before running.
#   1 rewrite the clean pool prompts with Qwen3.8-27B (1 GPU)                    scripts/rewrite_prompts.sh
#     (prompts already in <pool>.cache.jsonl are reused, so only the new ones are rewritten)
#   2 generate seeds 0-3 from the rewrites of the prompts not generated yet,
#     judge them against the original prompts and sub-prompts (4 x 1 GPU)        scripts/slurm/diag_all_in_one.sh
#   3 DPO pairs + SFT targets (CPU)                                                data/make_rewrite_data.py build
#   4 DPO arm and SFT arm (4 GPUs each)                                            scripts/train_offline_dpo.sh
#   5 per arm: export the LoRAs of $CKPTS (CPU), then regenerate and judge the 2,100 benchmark test prompts
#     at seed 0 with each (4 x 1 GPU each); compare with trig_rl/data/dpo_eval/scores (same environment)
# Every job starts only if the one before it succeeded (afterok); every step is resumable.
# Prerequisite: `python trig_rl/data/make_rewrite_data.py prompts` (writes the two prompt lists below).
# Usage: bash trig_rl/scripts/submit_rewrite_train.sh          env: CKPTS="2 4"  ARMS="dpo sft"
set -euo pipefail
cd /dpc/kuin0164/zsc/TRIG
RW=trig_rl/data/dpo_pool_rewrite
PY=/dpc/kuin0164/zsc/venv/ff/bin/python
CKPTS="${CKPTS:-2 4}"; ARMS="${ARMS:-dpo sft}"
for f in $RW/pool_prompts.jsonl $RW/prompts_original_new.jsonl; do [[ -s $f ]] || { echo "missing $f: run make_rewrite_data.py prompts"; exit 1; }; done
mkdir -p slurm_logs $RW/images/qwen_image_21 $RW/scores   # created up front: array tasks starting together race on mkdir
cpu() { sbatch --parsable --account=kuin0164 --partition=prod --cpus-per-task=2 --mem=32G \
          --output=slurm_logs/%x_%j.out --error=slurm_logs/%x_%j.err "$@"; }

uncached=$(python3 -c "import json,sys; c={json.loads(l)['data_id'] for l in open(sys.argv[2])}; \
print(sum(json.loads(l)['data_id'] not in c for l in open(sys.argv[1]) if l.strip()))" \
  $RW/pool_prompts.jsonl $RW/prompts.jsonl.cache.jsonl 2>/dev/null || echo all)
if [[ $uncached == 0 ]]; then  # every rewrite is cached: write $RW/prompts.jsonl from the cache, no server needed
  R=$(cpu --time=00:10:00 --job-name=trig_rewrite --wrap="set -e; cd $PWD; \
      /dpc/kuin0164/zsc/venv/vllm/bin/python trig_rl/data/rewrite_prompts.py --prompts $RW/pool_prompts.jsonl --out $RW/prompts.jsonl")
  echo "rewrite        $R (all cached, CPU)"
else                           # env REWRITE_ARGS (e.g. "--max-tokens 32768") reaches rewrite_prompts.py
  R=$(sbatch --parsable --time=01:30:00 --job-name=trig_rewrite trig_rl/scripts/rewrite_prompts.sh $RW/pool_prompts.jsonl $RW/prompts.jsonl)
  echo "rewrite        $R ($uncached to rewrite, 1 GPU)"
fi
G=$(DIAG_GEN_PROMPTS=$RW/prompts.jsonl DIAG_IMAGES=$RW/images DIAG_SCORES=$RW/scores \
    DIAG_SUBPROMPTS=trig_rl/data/train_prompts/subprompts.jsonl SKIP_ANALYZE=1 \
    sbatch --parsable --dependency=afterok:$R --array=0-3 --cpus-per-task=4 --mem=160G --time=04:00:00 \
      --job-name=trig_rewrite_gen scripts/slurm/diag_all_in_one.sh qwen_image_21 $RW/prompts_original_new.jsonl 0 1 2 3)
echo "generate+judge $G (array 0-3)"
B=$(cpu --dependency=afterok:$G --time=00:30:00 --job-name=trig_rewrite_data \
    --wrap="set -e; cd $PWD; $PY trig_rl/data/make_rewrite_data.py build --dtm trig_rl/data/dtm.json")
echo "build data     $B"

for arm in $ARMS; do
  S=$PWD/trig_rl/saves/trig_rewrite_${arm}_qwen_image_21/checkpoints
  T=$(env -u DPO_POOL sbatch --parsable --dependency=afterok:$B --gres=gpu:4 --cpus-per-task=8 --mem=360G --time=03:00:00 \
      --job-name=trig_rewrite_$arm trig_rl/scripts/train_offline_dpo.sh trig_rl/configs/rewrite_${arm}_qwen_image_21.yaml)
  X=$(cpu --dependency=afterok:$T --time=00:30:00 --job-name=trig_rewrite_${arm}_export \
      --wrap="set -e; cd $PWD; for c in $CKPTS; do $PY trig_rl/scripts/export_lora.py $S/checkpoint-\$c; done")
  echo "$arm train      $T, export $X"
  for c in $CKPTS; do
    E=trig_rl/data/rewrite_eval/${arm}_ckpt$c; mkdir -p $E/images/qwen_image_21_lora $E/scores
    V=$(TRIG_LORA=$S/checkpoint-$c/lora_transformer.safetensors DIAG_IMAGES=$E/images DIAG_SCORES=$E/scores \
        DIAG_SUBPROMPTS=data/diag/subprompts.jsonl SKIP_ANALYZE=1 \
        sbatch --parsable --dependency=afterok:$X --array=0-3 --cpus-per-task=4 --mem=160G --time=03:00:00 \
          --job-name=trig_rewrite_${arm}_test$c scripts/slurm/diag_all_in_one.sh qwen_image_21_lora data/diag/prompts_rl_test.jsonl 0)
    echo "$arm epoch $c test $V (array 0-3) -> $E/scores"
  done
done
