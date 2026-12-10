#!/usr/bin/env bash
# Training-only prompts for the 21 pairs (trig_rl/data/make_train_prompts.py): Claude Sonnet 5.5 through the
# Message Batches API. CPU only; mostly waits on two batches. The key is read from ~/.anthropic_env (never in
# the repo). Resumable: rerun to continue.   Usage: sbatch trig_rl/scripts/make_train_prompts.sh [out.jsonl]
#SBATCH --account=kuin0164
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_train_prompts
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source "$HOME/.anthropic_env"
cd /dpc/kuin0164/zsc/TRIG
OUT="${1:-trig_rl/data/train_prompts/train_prompts.jsonl}"
curl -s -o /dev/null -w "api reachable: HTTP %{http_code}\n" --max-time 20 https://api.anthropic.com/v1/models -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01"
/dpc/kuin0164/zsc/venv/vllm/bin/python trig_rl/data/make_train_prompts.py --out "$OUT" --poll 30
