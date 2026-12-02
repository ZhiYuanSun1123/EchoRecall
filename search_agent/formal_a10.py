import json
import os
import fcntl
import sqlite3
import sys
import time
from pathlib import Path

from exact_selector import SearchAgent

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "topk_qa_full"))
from a10_backend import Engine
from common import CAPS, REVIEW, FINAL, Retriever, parse_answer, question_text, read, save, stable_key
from config import ROOT
from common import checked_audio

out = base / "results" / "mmar-audio-exact-k-v1"
out.mkdir(parents=True, exist_ok=True)
lock=(out/"worker.lock").open("w")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
bank = read(ROOT / "memory_bank.json")
rows = sorted(read(ROOT / "eval_manifest.json"), key=lambda r: stable_key(r["id"]))
initials = read(ROOT / "initial_observations.json")
save(out / "sample.json", [row["id"] for row in rows])
engine = Engine()
# The text MLP is position-wise; split its long prefill along sequence length.
def chunked_mlp(forward):
    def apply(hidden_states):
        if hidden_states.shape[-2] <= 256:
            return forward(hidden_states)
        return engine.torch.cat([forward(block) for block in hidden_states.split(256, dim=-2)], dim=-2)
    return apply

for module in engine.model.modules():
    if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")):
        module.forward = chunked_mlp(module.forward)
tokenizer = engine.processor.tokenizer

def generate(prompt):
    messages = [dict(role="user",content=[dict(type="audio",audio="source-waveform"),dict(type="text",text=prompt)])]
    text = engine.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = engine.processor(text=text, audio=[audio], return_tensors="pt",
                              audio_kwargs=dict(sampling_rate=16000,truncation=False,padding="longest")).to(engine.device)
    frames = int(inputs["feature_attention_mask"].sum().item())
    assert frames >= len(audio)//engine.processor.feature_extractor.hop_length-2
    for key,value in inputs.items():
        if value.is_floating_point():
            inputs[key]=value.to(dtype=engine.dtype)
    cards = json.loads(prompt.split("\n", 1)[1])["candidates"]
    n = len(cards)
    if n < k:
        raise RuntimeError("Insufficient distinct candidates")
    # Each legal continuation encodes one candidate ID and a delimiter.
    prefix = inputs.input_ids.shape[1]
    pieces = {(pos, i): tokenizer.encode(("[" if pos == 0 else "")+str(i)+("]" if pos == k-1 else ","),add_special_tokens=False)
              for pos in range(k) for i in range(n)}
    def allowed(batch, ids):
        suffix = ids[prefix:].tolist()
        used = set()
        for pos in range(k):
            options = [(i,pieces[pos,i]) for i in range(n) if i not in used]
            complete = next(((i,t) for i,t in options if suffix[:len(t)] == t),None)
            if complete is None:
                return sorted({t[len(suffix)] for i,t in options if len(t)>len(suffix) and t[:len(suffix)]==suffix})
            i,t = complete
            used.add(i)
            suffix = suffix[len(t):]
        return [tokenizer.eos_token_id]
    with engine.torch.inference_mode():
        ids = engine.model.generate(**inputs, max_new_tokens=96, do_sample=False,
                                    prefix_allowed_tokens_fn=allowed,eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

agent = SearchAgent(Retriever(bank), generate)
ks = [1,3,5,7,10]
for index,row in enumerate(rows):
  for k in ks[index%5:]+ks[:index%5]:
    dest = out / f"top{k}" / f"{index:04}.json"
    if dest.exists():
        assert read(dest)["id"]==row["id"]
        continue
    obs = initials[row["id"]]["output"]
    audio = checked_audio(row)
    before = time.monotonic()
    selected, trace = agent.select(row["question"], obs, row["id"],depth=10,limit=k,choices=row["choices"])
    assert len(selected)==k
    seconds = time.monotonic() - before
    context = "\n\n".join(f"Historical memory {item['id']} (not current evidence):\n"+item["qa_text"]
                           for item in selected) or "(No relevant historical memory retrieved.)"
    q = question_text(row) + "\nInitial observations:\n" + obs
    review = engine.call(q+'\nHistorical material:\n'+context+'\n'+REVIEW,CAPS['review'],audio)
    final = engine.call(q+'\nWorking note:\n'+review['output']+'\n'+FINAL,CAPS['final'],audio)
    rec = dict(id=row["id"],selector_audio_pcm_sha256=row["pcm_sha256"],selector_audio_samples=len(audio),selector_question=row["question"],selector_choices=row["choices"],trace=trace, selection_seconds=seconds, review=review, final=final,
               prediction=parse_answer(final["output"],len(row["choices"])))
    save(dest,rec)
    print("completed",index+1,"K",k,"selected",len(selected),flush=True)
labels = read(ROOT/"scoring.json")
report={}
for k in ks:
    rr=[read(f) for f in sorted((out/f"top{k}").glob("*.json"))]
    assert len(rr)==1000
    correct=sum(r["prediction"]==labels[r["id"]]["answer"] for r in rr)
    report[f"top{k}"]=dict(correct=correct,accuracy=correct/1000,n=len(rr))
save(out/"summary.json",report)
print(report,flush=True)
