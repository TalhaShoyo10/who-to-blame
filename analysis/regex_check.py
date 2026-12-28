import csv, json, os, sys
import numpy as np

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
for r in runs:
    d = os.path.join(base, r)
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    def Sr(n):
        return float(ev[n]["S"])
    def Sj(n):
        return jd["results"][n]["S_judge"]
    out = {}
    for nm, S in (("judge", Sj), ("regex", Sr)):
        si, sf = S("inst"), S("F10")
        rec = lambda n: (S(n) - sf) / (si - sf)
        o = [
            "S inst %.2f F10 %.2f" % (si, sf),
            "2%%: foopt %.2f foratio %.2f ratio %.2f fo %.2f hard %.2f unif %.2f svd %.2f" % tuple(rec(x) for x in ("foopt_e2", "foratio_e2", "ratio_e2", "fo_e2", "hard_e2", "uniformd_e2", "svd_e2")),
            "hard-fo 5%% %+.2f 10%% %+.2f | ratio-foratio 2%% %+.2f 10%% %+.2f | opt-ratio 2%% %+.2f | unif kept/edit 10%% %.2f/%.2f" % (rec("hard_e5") - rec("fo_e5"), rec("hard_e10") - rec("fo_e10"), rec("ratio_e2") - rec("foratio_e2"), rec("ratio_e10") - rec("foratio_e10"), rec("opt_e2") - rec("ratio_e2"), rec("uniform_e10"), rec("uniformd_e10")),
        ]
        pts = [(x["T_recovery"], rec(x["name"])) for x in an["arms"] if x.get("T_recovery") is not None and x["name"] in ev and ev[x["name"]].get("S", "") != ""]
        b = []
        for lo, hi in ((-9, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 9)):
            v = [y for t, y in pts if lo <= t < hi]
            b.append("%.2f" % np.mean(v) if v else "-")
        o.append("S by T bin (<.25, .25-.5, .5-1, >1): " + " ".join(b))
        out[nm] = o
    print("=" * 90)
    print(r.split("/")[1])
    for i in range(len(out["judge"])):
        print("  judge: " + out["judge"][i])
        print("  regex: " + out["regex"][i])
