#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=/mnt/a11/sunzy25/code/audio-memory-qwen3-30b/.venv/lib/python3.10/site-packages
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export AUDIO_MEMORY_DIRECT_A10=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
# UUIDs ensure the physical NVIDIA-SMI cards3,4,5 regardless of enumeration order.
export CUDA_VISIBLE_DEVICES=GPU-e2edc4dc-30ae-91b5-12ac-f605d318e8d4,GPU-24fd19ae-e59e-0edb-b211-ea419640d930,GPU-0da85eab-4d00-4005-81b2-e5a89c5cb72c
TASK_PYTHON=/mnt/a11/sunzy25/anaconda3/envs/Qwen_Omni/bin/python
exec "$TASK_PYTHON" -u formal_a10.py
