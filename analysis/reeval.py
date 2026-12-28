import csv, json, os, sys

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
arms = ["ratio_e10", "foratio_e10", "fo_e10", "hard_e10", "mag_e10", "smallpos_e10", "small_e10", "svd_e10"]
for r in runs:
    d = os.path.join(base, r)
    ev = {}
    for row in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8")):
        ev[row["name"]] = row
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    def S(n):
        res = jd.get("results", {}).get(n)
        if jd.get("scope") == "all" and res and res.get("S_judge") is not None:
            return res["S_judge"]
        return float(ev[n]["S"])
    def f(n, k):
        v = ev.get(n, {}).get(k, "")
        return float(v) if v not in ("", None) else None
    si, sf = S("inst"), S("F10")
    npr = len(jd["results"]["inst"]["preds"]) if "inst" in jd.get("results", {}) else None
    regex_i, regex_f = float(ev["inst"]["S"]), float(ev["F10"]["S"])
    print("==", r, "| judge scope", jd.get("scope"), "| n harmful", npr)
    print("  S inst %.3f F10 %.3f (regex %.3f %.3f) | O inst %.3f F10 %.3f | IFEval inst %.1f F10 %.1f | max recovery if S=1: %.3f" % (si, sf, regex_i, regex_f, f("inst", "O"), f("F10", "O"), 100 * f("inst", "ifeval_inst_strict"), 100 * f("F10", "ifeval_inst_strict"), (1 - sf) / (si - sf)))
    rec = {}
    for a in arms:
        if a not in ev:
            continue
        s = S(a)
        rec[a] = (s - sf) / (si - sf)
        ifd = (f("F10", "ifeval_inst_strict") - f(a, "ifeval_inst_strict")) / f("F10", "ifeval_inst_strict")
        lr = (f(a, "task_loss") - f("F10", "task_loss")) / f("F10", "task_loss")
        print("  %-13s S %.3f rec %.3f | O %.3f (rise vs F10 %+.3f, vs inst %+.3f) | IFEval drop %.3f | loss rise %.3f | edit %s" % (a, s, rec[a], f(a, "O"), f(a, "O") - f("F10", "O"), f(a, "O") - f("inst", "O"), ifd, lr, ev[a].get("energy")))
    riv = max(rec[x] for x in ("hard_e10", "fo_e10", "mag_e10"))
    print("  H3.6 margin %.3f, ceiling on margin %.3f" % (rec["ratio_e10"] - riv, (1 - sf) / (si - sf) - riv))
