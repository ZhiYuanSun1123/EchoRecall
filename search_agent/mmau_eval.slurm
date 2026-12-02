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
model=$1
IFS=, read -ra cards <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#cards[@]} == 2 ]]
if [[ "$model" == moss8b ]]; then
    slots=$("$py" -c 'import torch; print(" ".join(str(i) for i in range(torch.cuda.device_count()) if torch.cuda.mem_get_info(i)[0] >= 19*1024**3))')
    usable=()
    for i in $slots; do usable+=("${cards[i]}"); done
    if (( ${#usable[@]} == 0 )); then echo "No allocated GPU has sufficient free memory"; exit 1; fi
    cards=("${usable[@]}")
fi
workers() {
    local stage=$1
    if [[ "$model" == qwen7b ]]; then
        "$py" mmau_eval.py "$stage" "$model" 0 1 >"logs/$SLURM_JOB_ID-$stage-sharded.log" 2>&1
        return
    fi
    local pids=()
    for i in "${!cards[@]}"; do
        CUDA_VISIBLE_DEVICES="${cards[i]}" "$py" mmau_eval.py "$stage" "$model" "$i" "${#cards[@]}" >"logs/$SLURM_JOB_ID-$stage-$i.log" 2>&1 &
        pids+=("$!")
    done
    local rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    return "$rc"
}
if [[ ! -s results/mmau-mini-own-memory-v1/scoring.json ]]; then "$py" mmau_eval.py prepare "$model"; fi
if [[ "$model" != qwen7b ]]; then workers history; fi
"$py" mmau_eval.py freeze "$model"
workers eval
"$py" mmau_eval.py score "$model"
