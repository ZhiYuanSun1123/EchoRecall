from pathlib import Path
BASE=Path(__file__).resolve().parent
PARENT=BASE.parent/'experiments/aria-qa2000-mmar'
ROOT=PARENT/'correct9315-fullqa-topk-unlimited-v1'
SOURCE=PARENT/'original-index-residual-v1'
PREVIOUS=SOURCE
DATA=Path('/mnt/a11/sunzy25/data/ARIA')
TOP_K={'top1':1,'top3':3,'top5':5,'top7':7}
ARMS={a:f'完整正确问答及推理链检索前{k}条' for a,k in TOP_K.items()}
RUNS=ARMS
