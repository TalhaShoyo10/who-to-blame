import csv, json, os, sys
import numpy as np
base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
def sp(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])
for r in runs:
    d = os.path.join(base, r)
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    rep = {x["name"] for x in an["arms"]}
    sj = lambda n: jd["results"][n]["S_judge"]
    sr = lambda n: float(ev[n]["S"])
    rj = lambda n: (sj(n) - sj("F10")) / (sj("inst") - sj("F10"))
    rr = lambda n: (sr(n) - sr("F10")) / (sr("inst") - sr("F10"))
    names = [n for n in ev if ev[n].get("S", "") != "" and n in jd["results"] and n not in ("inst", "F10")]
    out = [(n, rj(n), rr(n), ev[n].get("kind")) for n in names if abs(rj(n) - rr(n)) > 0.6]
    inrep = [n for n in names if n in rep]
    print(r.split("/")[1], "repair arms", len(inrep), "Spearman judge vs keyword over repair arms %.3f" % sp([rj(n) for n in inrep], [rr(n) for n in inrep]), "| all arms %.3f" % sp([rj(n) for n in names], [rr(n) for n in names]))
    print("   outliers:", [(n, round(a, 2), round(b, 2), k) for n, a, b, k in out][:8])
