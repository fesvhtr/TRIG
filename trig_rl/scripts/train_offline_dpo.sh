#!/usr/bin/env bash
# Offline DPO needs no judge at train time. Large job: ask before submitting.
# Usage: [DPO_POOL=trig_rl/data/dpo_pool] sbatch --gres=gpu:4 trig_rl/scripts/train_offline_dpo.sh [config.yaml]
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:2
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_dpo
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source /dpc/kuin0164/zsc/TRIG/scripts/slurm/lib.sh
trig_env ff
# DPO_POOL=<dir with prompts.jsonl, images/, scores/>: build the preference manifest from that image pool first.
if [[ -n "${DPO_POOL:-}" ]]; then
  python trig_rl/data/make_dpo_pairs.py --scores "$DPO_POOL/scores/${DPO_GEN:-qwen_image_21}__criteria*.jsonl" --images "$DPO_POOL/images/${DPO_GEN:-qwen_image_21}" \
    --prompts "$DPO_POOL/prompts.jsonl" --dtm trig_rl/data/dtm.json --out trig_rl/data/dpo_pairs --multiple-of "${DPO_MULTIPLE:-8}"   # processes x gradient_accumulation_steps
  [[ $(wc -l < trig_rl/data/dpo_pairs/train.jsonl) -ge 200 ]] || { echo "too few preference pairs, not training"; exit 1; }
fi
ff-train "${1:-trig_rl/configs/offline_dpo_qwen_image_21_trig.yaml}"
