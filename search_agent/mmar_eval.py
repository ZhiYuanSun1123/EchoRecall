"""Shared MMAR history screening and SearchAgent Top-K evaluation."""
import argparse
import json
import os
import sqlite3
import sys
from functools import partial
from pathlib import Path

if not sys.flags.utf8_mode:
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parent / "topk_qa_full"))
from common import checked_audio, ATTEMPT, CAPS, FINAL, INITIAL, REVIEW, Retriever, parse_answer, question_text, read, save, stable_key
from config import SOURCE
from exact_selector import SearchAgent

ks = [1, 3, 5, 7, 10]


def select_ids(engine, audio, k, prompt, *, returns_prompt=False):
    tokenizer = engine.processor.tokenizer
    inputs = engine.encode(prompt,audio)
    cards = json.loads(prompt.split("\n", 1)[1])["candidates"]
    n = len(cards)
    if n < k:
        raise RuntimeError("Insufficient distinct candidates")
    # Each legal continuation encodes one candidate ID and a delimiter.
    prefix = inputs["input_ids"].shape[1] if returns_prompt else 0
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
    return tokenizer.decode(ids[0, prefix:], skip_special_tokens=True).strip()


def history_rows():
    db = sqlite3.connect(f"file:{SOURCE}/pool.sqlite?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("ATTACH DATABASE ? AS state", (f"file:{SOURCE}/state.sqlite?mode=ro",))
    rows = [dict(row) for row in db.execute("""
        SELECT q.memory_id AS id, q.question, q.choices, q.answer, q.rationale,
               a.audio_path, a.audio_sha256, a.pcm_sha256
        FROM qa q JOIN state.audio a USING(file_name) ORDER BY a.seq
    """)]
    db.close()
    assert len(rows) == len({r['pcm_sha256'] for r in rows}) == 13498
    for row in rows:
        row["choices"] = json.loads(row["choices"])
    return rows


def freeze(rows, mmar):
    blocked = {r["pcm_sha256"] for r in mmar}
    bank = []
    for i, row in enumerate(rows):
        attempt = read(out / "history" / f"{i:05}.json")
        assert row["id"] == attempt["id"] and row["pcm_sha256"] not in blocked
        if attempt["prediction"] == row["answer"]:
            bank.append(dict(id=row["id"], pcm_sha256=row["pcm_sha256"],
                             retrieval_key=row["question"]+"\n"+attempt["output"],
                             qa_text=question_text(row)+"\nReference answer: "+row["answer"]
                                     +"\nReference rationale (fallible): "+row["rationale"]))
    bank.sort(key=lambda r: r["id"])
    save(out / "bank.json", bank)
    print("Frozen correct memories", len(bank), flush=True)


def summarize(mmar, include_direct=True, review_baseline=False):
    labels = read(SOURCE / "scoring.json")
    report = {}
    arms = (["direct"] if include_direct else []) + [f"top{k}" for k in ks]
    if review_baseline:
        arms.insert(0, "no_memory")
    for arm in arms:
        records = [read(out / arm / f"{i:04}.json") for i in range(len(mmar))]
        assert [r["id"] for r in records] == [r["id"] for r in mmar]
        correct = sum(r["prediction"] == labels[r["id"]]["answer"] for r in records)
        report[arm] = dict(n=len(records), correct=correct, accuracy=correct/len(records),
                           unparsed=sum(r["prediction"] is None for r in records))
    save(out / "summary.json", report)


def chunked(forward, torch):
    def apply(hidden_states):
        if hidden_states.shape[-2] <= 256:
            return forward(hidden_states)
        return torch.cat([forward(block) for block in hidden_states.split(256, dim=-2)], dim=-2)
    return apply


def main(engine_class, select, include_direct=False, review_baseline=False):
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["history", "freeze", "direct", "search", "summary"])
    p.add_argument("rank", nargs="?", type=int, default=0)
    p.add_argument("workers", nargs="?", type=int, default=1)
    args = p.parse_args()
    mmar = sorted(read(SOURCE/"eval_manifest.json"), key=lambda row: stable_key(row["id"]))
    assert len(mmar) == len({r["id"] for r in mmar}) == 1000
    rows = history_rows() if args.stage in ["history","freeze"] else mmar
    if args.stage == "freeze":
        return freeze(rows, mmar)
    if args.stage == "summary":
        return summarize(mmar, include_direct, review_baseline)
    engine = engine_class()
    for module in engine.model.modules():
        if all(hasattr(module, name) for name in ("gate_proj","up_proj","down_proj")):
            module.forward = chunked(module.forward, engine.torch)
    index = Retriever(read(out/"bank.json")) if args.stage == "search" else None
    for i in range(args.rank, len(rows), args.workers):
        row = rows[i]
        name = f"{i:05}.json" if args.stage == "history" else f"{i:04}.json"
        audio = checked_audio(row)
        q = question_text(row)
        if args.stage in ["history", "direct"]:
            dest = out/args.stage/name
            if dest.exists():
                assert read(dest)["id"] == row["id"]
                continue
            instruction = ATTEMPT if args.stage == "history" else "Listen to the current recording and choose the best supported option. Output ONLY <answer>X</answer>, replacing X with one valid option letter."
            cap = CAPS["attempt"] if args.stage == "history" else CAPS["final"]
            result = engine.call(q+"\n"+instruction, cap, audio)
            save(dest, dict(id=row["id"], **result, prediction=parse_answer(result["output"],len(row["choices"]))))
        else:
            obs_path = out/"initial"/name
            if not obs_path.exists():
                save(obs_path, engine.call("Question: "+row["question"]+"\n"+INITIAL, CAPS["initial"],audio))
            obs = read(obs_path)["output"]
            for k in ([0] + ks if review_baseline else ks):
                dest = out/(f"top{k}" if k else "no_memory")/name
                if dest.exists():
                    assert read(dest)["id"] == row["id"]
                    continue
                hits, trace = [], {"selected": []}
                if k:
                    agent = SearchAgent(index, partial(select, engine, audio, k))
                    hits, trace = agent.select(row["question"], obs, row["id"],depth=10,limit=k,choices=row["choices"])
                context = "\n\n".join(f"Historical memory {item['id']} (not current evidence):\n"+item["qa_text"] for item in hits)
                prompt = q+"\nInitial observations:\n"+obs
                review = engine.call(prompt+"\nHistorical material:\n"+context+"\n"+REVIEW,CAPS["review"],audio)
                final = engine.call(prompt+"\nWorking note:\n"+review["output"]+"\n"+FINAL,CAPS["final"],audio)
                save(dest,dict(id=row["id"], trace=trace, review=review, final=final,
                               prediction=parse_answer(final["output"],len(row["choices"]))))
        print(args.stage, i, row["id"], flush=True)

