#!/bin/bash
#SBATCH -p main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export PYTHONPATH=/mnt/a11/sunzy25/code/audio-memory-qwen3-30b/.venv/lib/python3.10/site-packages
export PYTHONUTF8=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=/mnt/a11/sunzy25/anaconda3/envs/Qwen_Omni/bin/python
exec "$py" avqa_original_mmar_topk.py "$@"
