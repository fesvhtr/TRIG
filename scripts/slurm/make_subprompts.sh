#!/usr/bin/env bash
# Write per-dimension sub-prompts with Claude Sonnet 5.5 (Message Batches API). CPU only; mostly waits on the batch.
# The key is read from ~/.anthropic_env (chmod 600, never in the repo). Resumable: rerun to continue.
# Usage: sbatch scripts/slurm/make_subprompts.sh [prompts.jsonl] [out.jsonl]
#SBATCH --account=kuin0164
#SBATCH --partition=prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=trig_subprompts
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source "$HOME/.anthropic_env"
cd /dpc/kuin0164/zsc/TRIG
PROMPTS="${1:-data/diag/prompts_sub.jsonl}"; OUT="${2:-data/diag/subprompts_sub.jsonl}"
curl -s -o /dev/null -w "api reachable: HTTP %{http_code}\n" --max-time 20 https://api.anthropic.com/v1/models -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01"
/dpc/kuin0164/zsc/venv/vllm/bin/python scripts/diag/make_subprompts.py --prompts "$PROMPTS" --out "$OUT" --poll 30
