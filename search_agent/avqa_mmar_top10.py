"""Matched MMAR SearchAgent Top-10 comparison with frozen AVQA banks."""
from functools import partial

from mmau_eval import make_engine, shared, SearchAgent

base = shared.base
data = base.parent / "experiments/avqa-memory-mmar"
out = base / "results/mmar-avqa-qwen7b-search-top10-v1"
sources = {"original": "correct958-qa-topk-unlimited-v1",
           "relabeled": "diverse447-qa-topk-unlimited-v1"}


def main():
    source = data / sources["original"]
    rows = sorted(shared.read(source / "eval_manifest.json"), key=lambda r: shared.stable_key(r["id"]))
    initial = shared.read(source / "initial_observations.json")
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    blocked = {r["pcm_sha256"] for r in rows}
    engine, select = make_engine("qwen7b")
    indices = {}
    for arm, folder in sources.items():
        bank = shared.read(data / folder / "memory_bank.json")
        assert not blocked.intersection(r["pcm_sha256"] for r in bank)
        indices[arm] = shared.Retriever(bank)
    for i, row in enumerate(rows):
        name = f"{i:04}.json"
        audio = shared.checked_audio(row)
        obs = initial[row["id"]]["output"]
        q = shared.question_text(row) + "\nInitial observations:\n" + obs
        for arm, index in indices.items():
            dest = out / arm / name
            if dest.exists():
                assert shared.read(dest)["id"] == row["id"]
                continue
            agent = SearchAgent(index, partial(select, engine, audio, 10))
            hits, trace = agent.select(row["question"], obs, row["id"], depth=10, limit=10, choices=row["choices"])
            context = "\n\n".join(f"Historical memory {h['id']} (not current evidence):\n" + h["qa_text"] for h in hits)
            review = engine.call(q + "\nHistorical material:\n" + context + "\n" + shared.REVIEW, shared.CAPS["review"], audio)
            final = engine.call(q + "\nWorking note:\n" + review["output"] + "\n" + shared.FINAL, shared.CAPS["final"], audio)
            shared.save(dest, dict(id=row["id"], trace=trace, review=review, final=final,
                                   prediction=shared.parse_answer(final["output"], len(row["choices"]))))
    labels = shared.read(source / "scoring.json")
    summary = {}
    for arm in sources:
        records = [shared.read(out / arm / f"{i:04}.json") for i in range(len(rows))]
        correct = sum(r["prediction"] == labels[r["id"]]["answer"] for r in records)
        summary[arm] = dict(n=len(records), correct=correct, accuracy=correct/len(records))
    shared.save(out / "summary.json", summary)


if __name__ == "__main__":
    main()
