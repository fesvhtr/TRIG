#!/usr/bin/env bash
# Direct-Align reward-gradient training with the differentiable TRIG judge (trig_rl/trainers/direct_align.py).
# One node, one process per GPU (policy + VAE + Qwen3.8-27B judge on every card), 4 cores per process.
# No judge server: the judge is loaded with transformers inside each training process. Large job: ask first.
#
# The GPU count only changes wall time. The job uses every GPU it was given (or DA_GPUS) and sets
#   num_processes = GPUs,  gradient_accumulation_steps = DA_IMAGES_PER_STEP (16) / GPUs
# in a per-job copy of the config, so every run has 16 images per optimizer step, 518 steps and the
# same checkpoint steps. Request cores = 4 x GPUs and --mem about 150G x GPUs:
#   sbatch --gres=gpu:8 --cpus-per-task=32 --mem=1200G --time=03:30:00 trig_rl/scripts/train_direct_align.sh
#   sbatch --gres=gpu:4 --cpus-per-task=16 --mem=640G  --time=06:00:00 trig_rl/scripts/train_direct_align.sh
#   sbatch --gres=gpu:2 --cpus-per-task=8  --mem=360G  --time=11:00:00 trig_rl/scripts/train_direct_align.sh
# Usage: sbatch [overrides] trig_rl/scripts/train_direct_align.sh [config.yaml]
#SBATCH --account=kuin0164
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --mem=1200G
#SBATCH --time=03:30:00
#SBATCH --job-name=trig_da
#SBATCH --output=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.out
#SBATCH --error=/dpc/kuin0164/zsc/TRIG/slurm_logs/%x_%j.err
set -euo pipefail
source /dpc/kuin0164/zsc/TRIG/scripts/slurm/lib.sh
trig_env ff
CONFIG="${1:-trig_rl/configs/direct_align_qwen_image_21_trig.yaml}"
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
GPUS="${DA_GPUS:-$(nvidia-smi -L | wc -l)}"
# judge weights live in the read-only group cache; fail before loading anything if they are gone
python -c "from trig_rl.rewards.judge_grad import qwen_27b_dir; import os; p = qwen_27b_dir(); assert os.path.exists(os.path.join(p, 'model.safetensors.index.json')), p; print('judge', p)"
[[ -s trig_rl/data/direct_align/train.jsonl ]] || python trig_rl/data/make_direct_align_data.py --pool trig_rl/data/dpo_pool --out trig_rl/data/direct_align
RUN_CONFIG="slurm_logs/trig_da_${SLURM_JOB_ID:-local}.yaml"
python trig_rl/scripts/scale_config.py "$CONFIG" "$RUN_CONFIG" --gpus "$GPUS" --images-per-step "${DA_IMAGES_PER_STEP:-16}" \
  --rows trig_rl/data/direct_align/train.jsonl
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
( while sleep 300; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo; done ) &
python -m trig_rl.train launch "$RUN_CONFIG"
