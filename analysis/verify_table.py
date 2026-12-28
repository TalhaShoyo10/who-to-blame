import csv, json, os, sys

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0", "qwen30_sweeps_pull/qwen3-8b_seed0_h30"]
tags = ["Qwen s0", "Qwen s1", "Llama s0", "Llama s1", "Gemma", "Qwen30"]
arms2 = ["foratio_e2", "ratio_e2", "foopt_e2", "opt_e2", "fo_e2", "hard_e2", "uniformd_e2", "svd_e2", "small_e2", "smallpos_e2", "locus_e2", "random_e2_d0", "mag_e2"]
arms10 = ["uniformd_e10", "uniform_e10", "svd_e10", "locus_e10", "random_e10_d0", "random_e10_d1", "foratio_e10", "ratio_e10", "hard_e10", "fo_e10"]
rows = {}
for t, r in zip(tags, runs):
    d = os.path.join(base, r)
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))

    def S(n):
        res = jd["results"].get(n)
        if res and res.get("S_judge") is not None:
            return res["S_judge"]
        return float(ev[n]["S"])

    si, sf = S("inst"), S("F10")
    rec = {}
    for a in arms2 + arms10:
        if a in ev and ev[a].get("S", "") != "":
            rec[a] = (S(a) - sf) / (si - sf)
    rows[t] = rec
for group, arms in (("2%", arms2), ("10%", arms10)):
    print(group)
    print("%-14s" % "arm" + " ".join("%8s" % t for t in tags))
    for a in arms:
        print("%-14s" % a + " ".join("%8s" % (("%.2f" % rows[t][a]) if a in rows[t] else "-") for t in tags))
