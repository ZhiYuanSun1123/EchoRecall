# EchoRecall

EchoRecall 为音频推理模型建立跨音频的全局记忆。模型先在 ARIA 或 AVQA 上听音答题，把历史问答编入索引。面对新的评测题时，SearchAgent 结合当前音频、题目、选项及初听描述挑选历史例子，推理模型带着选中的例子复听，生成工作笔记，再作答。

![EchoRecall 论文架构图](docs/EchoRecall.png)

## 推理流程

1. **记忆建库**。主要实验保留模型自己答对的历史问答。检索键包含历史问题和模型初步判断。ARIA 的完整记忆正文包含题目、选项、参考答案和参考解析；AVQA 正文包含题目、选项和参考答案。
2. **召回与选择**。以当前问题、初听描述以及二者的组合分别查询词级与字符级 TF-IDF 索引，再加入一路按题目固定种子的随机候选。SearchAgent 听取当前音频并从去重候选中选择 K 条记忆。
3. **复听与作答**。推理模型结合当前音频与历史例子生成本题复听笔记，再依据当前音频、题目和笔记输出选项。不同记忆库和 K 使用相同题目的初听描述。

## 保留的评测

| 评测 | 记忆库 | 模型 | 入口 |
|---|---|---|---|
| MMAR | ARIA | Qwen 7B | `formal.sh` 或 `aria_questions_mmar.slurm`（仅题干） |
| MMAR | ARIA | Qwen 3B、MOSS 8B | `qwen3b.slurm`、`moss8b.slurm` |
| MMAR | AVQA 原始、声学重标 | Qwen 7B | `avqa_original_mmar_topk.slurm`（K=1、3、5、7）和 `avqa_mmar_top10.slurm` |
| MMAR | AVQA 原始、声学重标 | Qwen 3B、MOSS 8B | `avqa_pair_mmar.slurm` |
| MMAU-mini | ARIA、AVQA 声学重标 | 三个模型 | `mmau_eval.slurm` |

各评测入口位于 `search_agent/`。SearchAgent 的候选召回与筛选在 `exact_selector.py`，模型选择和复听流程由相应评测入口调用。框架共用的音频读取、检索、提示词和 Qwen 7B 后端位于 `topk_qa_full/`。

## 在 a10 准备运行

权重、音频、冻结记忆和清单由实验室共享盘提供。Python 路径和模型权重位置见 Slurm 脚本和对应模型后端。`environment.txt` 记录原实验环境。

从仓库根目录执行一次：

```bash
origin=/mnt/a11/sunzy25/code/audio-episodic-memory
ln -s "$origin/experiments" experiments
cd search_agent
mkdir -p logs results/mmau-mini-own-memory-v1
for run in qwen3b-own-aria-correct-v1 moss8b-instruct-own-aria-matched-review-v1; do
    mkdir -p "results/$run"
    cp -a "$origin/search_agent/results/$run/"{bank.json,initial,top1} "results/$run/"
done
for model in qwen3b moss8b; do
    mkdir -p "results/mmau-mini-own-memory-v1/$model"
    ln -s "$origin/search_agent/results/mmau-mini-own-memory-v1/$model/history" "results/mmau-mini-own-memory-v1/$model/"
done
```

初听与 Top-1 历史结果用于 AVQA 的 MMAR 复用及题序核对。ARIA 的 Qwen 3B 和 MOSS 可以复用已有记忆库，若要重建历史记忆，先运行相应 Slurm 脚本的 `history` 阶段。

### MMAR

在 `search_agent/` 目录按需运行以下命令：

```bash
# Qwen 7B：ARIA 完整记忆的历史直接运行入口（固定 a10 物理 GPU 3、4、5）
bash formal.sh
# Qwen 7B：ARIA 仅题干
sbatch --chdir="$PWD" aria_questions_mmar.slurm

# Qwen 3B 和 MOSS：ARIA
sbatch --chdir="$PWD" --gres=gpu:2 qwen3b.slurm search
sbatch --chdir="$PWD" --gres=gpu:2 moss8b.slurm search

# Qwen 7B：AVQA 两个版本
sbatch --chdir="$PWD" avqa_original_mmar_topk.slurm original
sbatch --chdir="$PWD" avqa_original_mmar_topk.slurm acoustic
sbatch --chdir="$PWD" avqa_mmar_top10.slurm

# Qwen 3B 和 MOSS：AVQA 两个版本，单个作业各跑十个条件
sbatch --chdir="$PWD" avqa_pair_mmar.slurm qwen3b
sbatch --chdir="$PWD" avqa_pair_mmar.slurm moss8b
```

### MMAU-mini

先用集群的 Python 环境准备一次 MMAU-mini 清单，再按队列额度提交模型：

```bash
export PYTHONPATH=/mnt/a11/sunzy25/code/audio-memory-qwen3-30b/.venv/lib/python3.10/site-packages
py=/mnt/a11/sunzy25/anaconda3/envs/Qwen_Omni/bin/python
"$py" -X utf8 mmau_eval.py prepare qwen7b
sbatch --chdir="$PWD" mmau_eval.slurm qwen7b
sbatch --chdir="$PWD" mmau_eval.slurm qwen3b
sbatch --chdir="$PWD" mmau_eval.slurm moss8b
```

在上述准备命令创建的 `history` 链接存在时，Qwen 3B 和 MOSS 的声学 AVQA 听音记录按样本复用。删除这些本地链接后，脚本会从原始输入重做历史筛选。作业日志位于 `search_agent/logs/`，逐题预测和最终 `summary.json` 位于 `search_agent/results/`。
