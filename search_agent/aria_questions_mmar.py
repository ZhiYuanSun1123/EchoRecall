"""MMAR ablation: keep the original ARIA retrieval keys, show question stems only."""
from collections import Counter
from functools import partial
import re

from mmau_eval import ROOT, SearchAgent, make_engine, shared

out = shared.base / "results/mmar-aria-questions-only-v1"


def main():
    bank = shared.read(ROOT / "memory_bank.json")
    rows = sorted(shared.read(ROOT / "eval_manifest.json"), key=lambda r: shared.stable_key(r["id"]))
    assert len({m["id"] for m in bank}) == len(bank) == 9315
    assert len({r["id"] for r in rows}) == len(rows) == 1000
    sizes = Counter()
    for m in bank:
        text = m["qa_text"]
        stems = re.findall(r"^Question: (.+?)\nOptions:\n", text, flags=re.M | re.S)
        assert len(stems) == text.count("Reference answer:") and stems
        assert all(not re.search(r"(?m)^(Options:|Reference |Question:|[A-Z]\. )", s) for s in stems)
        m["qa_text"] = "\n\n".join("Question: " + s for s in stems)
        sizes[len(stems)] += 1
    shared.save(out / "settings.json", dict(source=str(ROOT), memory_count=len(bank), stems_per_memory=dict(sizes),
                retrieval_key="original unchanged", candidate_and_review_text="all historical question stems only",
                ks=shared.ks, depth=10, n=len(rows)))
    print("validated bank", sizes, flush=True)
    obs_by_id = shared.read(ROOT / "initial_observations.json")
    retriever = shared.Retriever(bank)
    engine, select = make_engine("qwen7b")
    for i, row in enumerate(rows):
        aud = shared.checked_audio(row)
        obs = obs_by_id[row["id"]]["output"]
        question = shared.question_text(row) + "\nInitial observations:\n" + obs
        start = i % len(shared.ks)
        for k in shared.ks[start:] + shared.ks[:start]:
            dest = out / f"top{k}" / f"{i:04}.json"
            if dest.exists():
                assert shared.read(dest)["id"] == row["id"]
                continue
            agent = SearchAgent(retriever, partial(select, engine, aud, k))
            hits, trace = agent.select(row["question"], obs, row["id"], depth=10, limit=k, choices=row["choices"])
            context = "\n\n".join(f"Historical memory {m['id']} (not current evidence):\n" + m["qa_text"] for m in hits)
            review = engine.call(question + "\nHistorical material:\n" + context + "\n" + shared.REVIEW, shared.CAPS["review"], aud)
            final = engine.call(question + "\nWorking note:\n" + review["output"] + "\n" + shared.FINAL, shared.CAPS["final"], aud)
            shared.save(dest, dict(id=row["id"], trace=trace, review=review, final=final,
                                   prediction=shared.parse_answer(final["output"], len(row["choices"]))))
    labels = shared.read(ROOT / "scoring.json")
    report = {}
    for k in shared.ks:
        records = [shared.read(out / f"top{k}" / f"{i:04}.json") for i in range(len(rows))]
        correct = sum(r["prediction"] == labels[r["id"]]["answer"] for r in records)
        report[f"top{k}"] = dict(n=len(records), correct=correct, accuracy=correct/len(records))
    shared.save(out / "summary.json", report)


if __name__ == "__main__":
    main()
