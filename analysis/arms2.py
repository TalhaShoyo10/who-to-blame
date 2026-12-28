import csv, json, os, sys

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
names = ["opt_e2", "foopt_e2", "ratio_e2", "foratio_e2", "fo_e2", "hard_e2", "uniformd_e2", "svd_e2", "uniformd_e10", "locus_e10", "random_e10_d0", "svd_e10"]
for r in runs:
    d = os.path.join(base, r)
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    def S(n):
        res = jd["results"].get(n)
        if res and res.get("S_judge") is not None:
            return res["S_judge"]
        return float(ev[n]["S"])
    si, sf = S("inst"), S("F10")
    out = []
    for a in names:
        if a in ev and ev[a].get("S", "") != "":
            out.append("%s %.2f (O %.3f)" % (a, (S(a) - sf) / (si - sf), float(ev[a]["O"])))
    print(r.split("/")[1])
    print("   " + " | ".join(out))
