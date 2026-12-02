"""Original Omni-R1 AVQA memory, four missing MMAR SearchAgent settings."""
import argparse
from functools import partial

from mmau_eval import make_engine, shared, SearchAgent

base = shared.base
data = base.parent / "experiments/avqa-memory-mmar"
ks = (1, 3, 5, 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory", nargs="?", default="original", choices=("original", "acoustic"))
    args = parser.parse_args()
    folder, count = {
        "original": ("correct958-qa-topk-unlimited-v1", 958),
        "acoustic": ("diverse447-qa-topk-unlimited-v1", 447),
    }[args.memory]
    source = data / folder
    out = base / f"results/mmar-avqa-{args.memory}-qwen7b-search-top1357-v1"
    rows = sorted(shared.read(source / "eval_manifest.json"), key=lambda r: shared.stable_key(r["id"]))
    initial = shared.read(source / "initial_observations.json")
    assert len(rows) == len({r["id"] for r in rows}) == 1000
    blocked = {r["pcm_sha256"] for r in rows}
    engine, select = make_engine("qwen7b")
    bank = shared.read(source / "memory_bank.json")
    assert len(bank) == count and not blocked.intersection(r["pcm_sha256"] for r in bank)
    index = shared.Retriever(bank)
    for i, row in enumerate(rows):
        name = f"{i:04}.json"
        audio = shared.checked_audio(row)
        obs = initial[row["id"]]["output"]
        q = shared.question_text(row) + "\nInitial observations:\n" + obs
        for k in ks:
            arm = f"top{k}"
            dest = out / arm / name
            if dest.exists():
                assert shared.read(dest)["id"] == row["id"]
                continue
            agent = SearchAgent(index, partial(select, engine, audio, k))
            hits, trace = agent.select(row["question"], obs, row["id"], depth=10, limit=k, choices=row["choices"])
            context = "\n\n".join(f"Historical memory {h['id']} (not current evidence):\n" + h["qa_text"] for h in hits)
            review = engine.call(q + "\nHistorical material:\n" + context + "\n" + shared.REVIEW, shared.CAPS["review"], audio)
            final = engine.call(q + "\nWorking note:\n" + review["output"] + "\n" + shared.FINAL, shared.CAPS["final"], audio)
            shared.save(dest, dict(id=row["id"], trace=trace, review=review, final=final,
                                   prediction=shared.parse_answer(final["output"], len(row["choices"]))))
    labels = shared.read(source / "scoring.json")
    summary = {}
    for k in ks:
        arm = f"top{k}"
        records = [shared.read(out / arm / f"{i:04}.json") for i in range(len(rows))]
        correct = sum(r["prediction"] == labels[r["id"]]["answer"] for r in records)
        summary[arm] = dict(n=len(records), correct=correct, accuracy=correct/len(records))
    shared.save(out / "summary.json", summary)


if __name__ == "__main__":
    main()
