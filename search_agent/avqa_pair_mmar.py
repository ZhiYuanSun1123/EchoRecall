"""Full MMAR with model-specific original and acoustic AVQA memories."""
import argparse
from functools import partial
from pathlib import Path

from mmau_eval import SearchAgent, make_engine, load_audio, pcm_sha, root as mmau, shared

results = shared.base / "results"
output = results / "mmar-avqa-original-acoustic-own-topk-v1"
inputs = shared.base.parent / "experiments/avqa-memory-mmar"
sources = {"original": "balanced-file1500-correct-qa-v1", "acoustic": "diverse1500-correct-qa-v1"}
previous = {"qwen3b": "qwen3b-own-aria-correct-v1", "moss8b": "moss8b-instruct-own-aria-matched-review-v1"}


def candidates(source):
    rows = shared.read(inputs / sources[source] / "candidate_supervision.json")
    assert len(rows) == len({r["id"] for r in rows}) == 1500
    return rows


def freeze(model, source, blocked):
    history = output / model / "original_history" if source == "original" else mmau / model / "history"
    seen = set(blocked)
    bank = []
    rows = candidates(source)
    for i, row in sorted(enumerate(rows), key=lambda item: item[1]["id"]):
        rec = shared.read(history / f"{i:04}.json")
        assert rec["id"] == row["id"]
        h = rec["pcm_sha256"]
        if rec["prediction"] == row["answer"] and h not in seen:
            seen.add(h)
            bank.append(dict(id=row["id"], pcm_sha256=h, retrieval_key=row["question"]+"\n"+rec["output"],
                             qa_text=shared.question_text(row)+"\nReference answer: "+row["answer"]))
    assert len(bank) >= max(shared.ks)
    shared.save(output / model / f"{source}_bank.json", bank)
    return bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=previous)
    model = parser.parse_args().model
    dest = output / model
    engine, select = make_engine(model)
    for i, row in enumerate(candidates("original")):
        path = dest / "original_history" / f"{i:04}.json"
        if path.exists():
            assert shared.read(path)["id"] == row["id"]
            continue
        audio = shared.checked_audio(row) if "pcm_sha256" in row else load_audio(
            str(Path("/mnt/a10/sunzy25/data/avqa/Train/unlabeled") / row["file_name"]))
        rec = engine.call(shared.question_text(row)+"\n"+shared.ATTEMPT, shared.CAPS["attempt"], audio)
        shared.save(path, dict(id=row["id"], pcm_sha256=pcm_sha(audio), **rec,
                               prediction=shared.parse_answer(rec["output"], len(row["choices"]))))
    mmar = sorted(shared.read(shared.SOURCE / "eval_manifest.json"), key=lambda r: shared.stable_key(r["id"]))
    assert len(mmar) == len({r["id"] for r in mmar}) == 1000
    blocked = {r["pcm_sha256"] for r in mmar}
    indices = {s: shared.Retriever(freeze(model, s, blocked)) for s in sources}
    arms = [(s, k) for k in shared.ks for s in sources]
    for i, row in enumerate(mmar):
        name = f"{i:04}.json"
        old = results / previous[model]
        assert shared.read(old / "top1" / name)["id"] == row["id"]
        obs = shared.read(old / "initial" / name)["output"]
        audio = shared.checked_audio(row)
        q = shared.question_text(row)+"\nInitial observations:\n"+obs
        for s, k in arms:
            path = dest / f"{s}_top{k}" / name
            if path.exists():
                assert shared.read(path)["id"] == row["id"]
                continue
            agent = SearchAgent(indices[s], partial(select, engine, audio, k))
            hits, trace = agent.select(row["question"], obs, row["id"], depth=10, limit=k, choices=row["choices"])
            context = "\n\n".join(f"Historical memory {h['id']} (not current evidence):\n"+h["qa_text"] for h in hits)
            review = engine.call(q+"\nHistorical material:\n"+context+"\n"+shared.REVIEW, shared.CAPS["review"], audio)
            final = engine.call(q+"\nWorking note:\n"+review["output"]+"\n"+shared.FINAL, shared.CAPS["final"], audio)
            shared.save(path, dict(id=row["id"], trace=trace, review=review, final=final,
                                   prediction=shared.parse_answer(final["output"], len(row["choices"]))))
        print("completed", i+1, flush=True)
    labels = shared.read(shared.SOURCE / "scoring.json")
    report = {}
    for s, k in arms:
        arm = f"{s}_top{k}"
        records = [shared.read(dest / arm / f"{i:04}.json") for i in range(len(mmar))]
        assert [r["id"] for r in records] == [r["id"] for r in mmar]
        correct = sum(r["prediction"] == labels[r["id"]]["answer"] for r in records)
        report[arm] = dict(correct=correct, n=len(records), accuracy=correct/len(records))
    shared.save(dest / "summary.json", report)


if __name__ == "__main__":
    main()
