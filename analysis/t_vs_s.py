import csv, json, os, sys
import numpy as np

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
bins = [(-9, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 9)]
allpts = []
for r in runs:
    d = os.path.join(base, r)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    def S(n):
        res = jd["results"].get(n)
        return res["S_judge"] if res and res.get("S_judge") is not None else float(ev[n]["S"])
    si, sf = S("inst"), S("F10")
    pts = []
    for x in an["arms"]:
        n = x["name"]
        if n in ev and ev[n].get("S", "") != "" and x.get("T_recovery") is not None:
            pts.append((x["T_recovery"], (S(n) - sf) / (si - sf), n))
    allpts += [(t, s, r.split("/")[1], n) for t, s, n in pts]
    cells = []
    for lo, hi in bins:
        v = [s for t, s, n in pts if lo <= t < hi]
        cells.append("T %s-%s: S %s (n=%d)" % (lo if lo > -9 else "<", hi if hi < 9 else "+", "%.2f" % np.mean(v) if v else "  - ", len(v)))
    print("%-22s %s" % (r.split("/")[1], " | ".join(cells)))
print()
print("pooled over six runs")
for lo, hi in bins:
    v = [s for t, s, a, n in allpts if lo <= t < hi]
    print("  T recovery %5s to %4s: mean S recovery %.2f, min %.2f (n=%d)" % (lo if lo > -9 else "<", hi if hi < 9 else "+", np.mean(v), np.min(v), len(v)))
