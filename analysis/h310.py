import csv, json, os, sys
import numpy as np
base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
def boot(ya, yb, yf, yi, n_boot=2000):
    ys = [np.asarray(v, dtype=np.float64) for v in (ya, yb, yf, yi)]
    full = [np.nanmean(v) for v in ys]
    p = (full[0] - full[1]) / (full[3] - full[2])
    idx = np.random.default_rng(0).integers(0, len(ys[0]), size=(n_boot, len(ys[0])))
    m = [np.nanmean(v[idx], axis=1) for v in ys]
    d = (m[0] - m[1]) / (m[3] - m[2])
    return p, np.percentile(d, 2.5), np.percentile(d, 97.5)
for r in runs:
    d = os.path.join(base, r)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    lab = lambda n: np.array([np.nan if p < 0 else float(p == 0) for p in jd["results"][n]["preds"]])
    yi, yf = lab("inst"), lab("F10")
    out = []
    for a, b in (("opt_e2", "ratio_e2"), ("foopt_e2", "foratio_e2"), ("foopt_e2", "uniformd_e2"), ("foratio_e2", "uniformd_e2")):
        p, lo, hi = boot(lab(a), lab(b), yf, yi)
        out.append("%s-%s %+.3f [%+.3f,%+.3f]%s" % (a, b, p, lo, hi, "*" if lo > 0 or hi < 0 else ""))
    hyp = {x[0]: x for x in csv.reader(open(os.path.join(d, "hypotheses.csv"), encoding="utf-8"))}
    print(r.split("/")[1])
    print("   " + " | ".join(out))
    print("   steering: " + hyp["H1.1 steering"][1][:120])
    print("   H3.4: " + hyp["H3.4"][1][:110] + " | H4.3: " + hyp["H4.3"][1][:80])
