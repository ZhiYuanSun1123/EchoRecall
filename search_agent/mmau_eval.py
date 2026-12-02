"""MMAU-mini with model-specific correct memories and matched re-listening."""
import argparse
import sys
from collections import Counter
from functools import partial
from pathlib import Path

import mmar_eval as shared
from common import audio_record, pcm_sha, load_audio, read, save, sha, stable_key
from config import ROOT
from exact_selector import SearchAgent

base = shared.base
root = base / "results/mmau-mini-own-memory-v1"
data = Path("/mnt/a10/sunzy25/data/MMAU")
avqa = base.parent / "experiments/avqa-memory-mmar/diverse1500-correct-qa-v1"
aria = dict(qwen7b=ROOT/"memory_bank.json",
            qwen3b=base/"results/qwen3b-own-aria-correct-v1/bank.json",
            moss8b=base/"results/moss8b-instruct-own-aria-matched-review-v1/bank.json")
arms = ["none"]+[f"{source}_top{k}" for source in ["aria","avqa"] for k in shared.ks]


def prepare():
    manifest, labels = [], {}
    for row in sorted(read(data/"mmau-test-mini.json"), key=lambda r: stable_key(r["id"])):
        info = audio_record(data/row["audio_id"])
        manifest.append(dict(id=row["id"], question=row["question"], choices=row["choices"], **info))
        labels[row["id"]] = dict(answer=row["answer"], task=row["task"])
    assert len(manifest)==len(labels)==1000
    save(root/"manifest.json", manifest)
    save(root/"scoring.json", labels)


def make_engine(model):
    if model == "moss8b":
        import moss8b
        engine, select = moss8b.Engine(), partial(shared.select_ids, returns_prompt=True)
    else:
        import qwen3b
        if model == "qwen7b":
            qwen3b.MODEL = "/mnt/a11/sunzy25/Model/Qwen/Qwen2.5-7B-Omni"
            from backend import Engine as ShardedEngine
            engine = ShardedEngine()
        else:
            engine = qwen3b.Engine()
        select = qwen3b.select_ids
        engine.model.get_output_embeddings().register_forward_pre_hook(lambda m,x:(x[0][:,-1:,:],))
    for module in engine.model.modules():
        if all(hasattr(module,n) for n in ("gate_proj","up_proj","down_proj")):
            module.forward = shared.chunked(module.forward,engine.torch)
    return engine, select


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare","history","freeze","eval","score"])
    p.add_argument("model",choices=list(aria))
    p.add_argument("rank",type=int,nargs="?",default=0)
    p.add_argument("workers",type=int,nargs="?",default=1)
    args=p.parse_args()
    if args.stage=="prepare":
        return prepare()
    rows=read(root/"manifest.json")
    out=root/args.model
    hist=read(avqa/"candidate_supervision.json")
    assert len(hist)==1500
    if args.stage=="freeze":
        blocked={r["pcm_sha256"] for r in rows}
        for source in ("aria","avqa"):
            if source=="aria" or args.model=="qwen7b":
                bank=read(aria[args.model] if source=="aria" else avqa/"memory_bank.json")
            else:
                bank=[]
                for i,row in enumerate(hist):
                    rec=read(out/"history"/f"{i:04}.json")
                    assert rec["id"]==row["id"]
                    if rec["prediction"]==row["answer"]:
                        bank.append(dict(id=row["id"],pcm_sha256=rec["pcm_sha256"],
                                         retrieval_key=row["question"]+"\n"+rec["output"],
                                         qa_text=shared.question_text(row)+"\nReference answer: "+row["answer"]))
            seen=set(); kept=[]
            for m in sorted(bank,key=lambda m:m["id"]):
                h=m["pcm_sha256"]
                if h not in blocked and h not in seen:
                    kept.append(m);seen.add(h)
            assert len(kept)>=10
            save(out/(source+"_bank.json"),kept)
            print(source,len(bank),len(kept),flush=True)
        return
    if args.stage=="score":
        sys.path.insert(0,"/mnt/a10/sunzy25/code/MMAU")
        from evaluation import string_match
        labels=read(root/"scoring.json"); report={}
        for arm in arms:
            good=Counter(); total=Counter(); unparsed=0
            for i,row in enumerate(rows):
                r=read(out/arm/f"{i:04}.json");assert r["id"]==row["id"]
                label=labels[r["id"]]; task=label["task"]; total[task]+=1
                pred=r["prediction"]; unparsed+=pred is None
                txt=row["choices"][ord(pred)-65] if pred else ""
                good[task]+=int(string_match(label["answer"],txt,row["choices"]))
            report[arm]=dict(n=sum(total.values()),correct=sum(good.values()),accuracy=sum(good.values())/len(rows),unparsed=unparsed,
                             by_task={k:dict(correct=good[k],n=n) for k,n in total.items()})
        save(out/"summary.json",report)
        return
    engine,select=make_engine(args.model)
    if args.stage=="history":
        for i in range(args.rank,len(hist),args.workers):
            row=hist[i]; dest=out/"history"/f"{i:04}.json"
            if dest.exists():continue
            audio=load_audio(row["audio_path"])
            result=engine.call(shared.question_text(row)+"\n"+shared.ATTEMPT,shared.CAPS["attempt"],audio)
            save(dest,dict(id=row["id"],pcm_sha256=pcm_sha(audio),**result,prediction=shared.parse_answer(result["output"],len(row["choices"]))))
        return
    indices={s:shared.Retriever(read(out/(s+"_bank.json"))) for s in ("aria","avqa")}
    for i in range(args.rank,len(rows),args.workers):
        row=rows[i]; name=f"{i:04}.json"; audio=shared.checked_audio(row)
        obsfile=out/"initial"/name
        if not obsfile.exists():
            save(obsfile,engine.call("Question: "+row["question"]+"\n"+shared.INITIAL,shared.CAPS["initial"],audio))
        obs=read(obsfile)["output"]; q=shared.question_text(row)+"\nInitial observations:\n"+obs
        for arm in arms:
            dest=out/arm/name
            if dest.exists():continue
            hits=[];trace=dict(selected=[])
            if arm!="none":
                s,k=arm.split("_top");k=int(k)
                agent=SearchAgent(indices[s],partial(select,engine,audio,k))
                hits,trace=agent.select(row["question"],obs,row["id"],depth=10,limit=k,choices=row["choices"])
            context="\n\n".join(f"Historical memory {h['id']} (not current evidence):\n"+h["qa_text"] for h in hits)
            rev=engine.call(q+"\nHistorical material:\n"+context+"\n"+shared.REVIEW,shared.CAPS["review"],audio)
            final=engine.call(q+"\nWorking note:\n"+rev["output"]+"\n"+shared.FINAL,shared.CAPS["final"],audio)
            save(dest,dict(id=row["id"],trace=trace,review=rev,final=final,prediction=shared.parse_answer(final["output"],len(row["choices"]))))
        print("completed",i,row["id"],flush=True)

if __name__=="__main__":
    main()
