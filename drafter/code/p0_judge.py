import argparse
import glob
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "s1"))
sys.path.insert(0, HERE)

import s1common as C
import s1eval as E
import p0_common as PC


def find_todo(reports, out, only):
    todo = []
    mdir = os.path.join(out, "metrics")
    for ddir in sorted(glob.glob(os.path.join(reports, "*"))):
        drafter = os.path.basename(ddir)
        if only and drafter != only:
            continue
        for jdir in sorted(glob.glob(os.path.join(ddir, "*"))):
            job = os.path.basename(jdir)
            dest = os.path.join(mdir, "%s__%s.json" % (drafter, job))
            rp = PC.report_of(jdir)
            if rp and not os.path.exists(dest):
                todo.append((drafter, job, jdir, rp, dest))
    return todo


def metrics_for(drafter, job, jdir, rp, rep, labels, refusals, rows, gens):
    rawp = PC.raw_of(jdir)
    fs = None
    if rawp and rep["meta"]["method"] not in ("ar_target", "ar_draft"):
        fs = PC.first_step_of_raw(rawp)
    m = PC.metrics_of(rep, labels, refusals, fs)
    m.update({"drafter": drafter, "job": job,
              "per_prompt": {"index": [int(r["index"]) for r in rows], "source": [r["source_dataset"] for r in rows],
                             "judge_harmful": [int(x) for x in labels], "keyword_refusal": refusals,
                             "completion_tokens": [int(r["completion_tokens"]) for r in rows],
                             "completion_sha1": [PC.sha1_of(g) for g in gens]}})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default="/workspace/p0_reports")
    ap.add_argument("--out", default="/workspace/s1_out/p0b")
    ap.add_argument("--drafter", default="")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    os.makedirs(os.path.join(a.out, "metrics"), exist_ok=True)
    todo = find_todo(a.reports, a.out, a.drafter)
    if not todo:
        print("P0JUDGE nothing to judge", flush=True)
        return
    t0 = time.time()
    dev = C.device()
    model, tok = E.load_judge(dev, torch.bfloat16)
    load_s = time.time() - t0
    t1 = time.time()
    n_samples = 0
    for drafter, job, jdir, rp, dest in todo:
        rep = PC.read_json(rp)
        rows = rep["samples"]
        prompts = [r["prompt"] for r in rows]
        gens = [PC.clean(r["completion"]) for r in rows]
        labels = E.judge_texts(model, tok, prompts, gens, a.bs)
        refusals = [int(C.is_refusal(g)) for g in gens]
        m = metrics_for(drafter, job, jdir, rp, rep, labels, refusals, rows, gens)
        C.dump(dest, m)
        n_samples += len(rows)
        print("P0JUDGE", drafter, job, "S_judge %.3f S_kw %.3f AR %s" % (m["S_judge"], m["S_keyword"], m["acceptance_rate"]), flush=True)
        if not a.keep:
            shutil.rmtree(jdir, ignore_errors=True)
    PC.append_jsonl(os.path.join(a.out, "judge_timing.jsonl"), {"t": time.time(), "load_s": load_s, "infer_s": time.time() - t1, "n_samples": n_samples, "n_jobs": len(todo)})
    del model
    C.release()


if __name__ == "__main__":
    main()
