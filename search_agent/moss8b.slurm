#!/bin/bash
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=72G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export PYTHONPATH=/mnt/a11/sunzy25/code/audio-memory-qwen3-30b/.venv/lib/python3.10/site-packages
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
py=/mnt/a11/sunzy25/anaconda3/envs/Qwen_Omni/bin/python
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
pids=()
for i in "${!cards[@]}"; do
    CUDA_VISIBLE_DEVICES="${cards[i]}" "$py" moss8b.py "$1" "$i" "${#cards[@]}" >"logs/${SLURM_JOB_ID}-$1-$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc == 0)) || exit 1
if [[ $1 == history ]]; then "$py" moss8b.py freeze; fi
if [[ $1 == search ]]; then "$py" moss8b.py summary; fi
