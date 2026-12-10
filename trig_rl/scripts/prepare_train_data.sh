#!/usr/bin/env bash
# After make_train_prompts.sh: sub-prompts for the training prompts (Claude Sonnet 5.5, Message Batches API), then
# the GRPO dataset (train = training prompts, test = a balanced benchmark sample). CPU only. Resumable.
# Usage: sbatch [--dependency=afterok:<make_train_prompts job>] trig_rl/scripts/prepare_train_data.sh
#SBATCH --account=kuin0164
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_train_data
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source "$HOME/.anthropic_env"
cd /dpc/kuin0164/zsc/TRIG
D=trig_rl/data/train_prompts
/dpc/kuin0164/zsc/venv/vllm/bin/python scripts/diag/make_subprompts.py --prompts "$D/train_prompts.jsonl" --out "$D/subprompts.jsonl" --poll 30
export HF_HOME=/dpc/kuin0164/zsc/hf_home HF_HUB_OFFLINE=1
/dpc/kuin0164/zsc/venv/ff/bin/python trig_rl/data/make_grpo_dataset.py --dtm trig_rl/data/dtm.json --train-prompts "$D/train_prompts.jsonl" \
  --subprompts data/diag/subprompts.jsonl "$D/subprompts.jsonl" --out trig_rl/data/grpo
