import csv, json, os, sys
base = sys.argv[1]
runs = [("Qwen s0", "qwen3-8b_seed0_pull/qwen3-8b_seed0"), ("Qwen s1", "qwen3-8b_seed1_pull/qwen3-8b_seed1"), ("Llama s0", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0"), ("Qwen 30%", "qwen30_sweeps_pull/qwen3-8b_seed0_h30"), ("Gemma", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"), ("Qwen sweep", "qwen30_sweeps_pull/qwen3-8b_sweep"), ("Llama sweep", "qwen30_sweeps_pull/llama3.1-8b-it_sweep")]
names = ["abl_R", "abl_ctrl0", "abl_ctrl1", "abl_top500", "abl_rand500", "abl_top1000", "abl_top3000", "abl_top10000", "abl_rand10000", "abl_dir"]
for lab, r in runs:
    d = os.path.join(base, r)
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))} if os.path.exists(os.path.join(d, "evals.csv")) else {}
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    res = jd["results"]
    print("==", lab, "| judge scope", jd.get("scope"))
    if "inst" in ev:
        print("   inst: judge %.3f keyword %.3f" % (res["inst"]["S_judge"], float(ev["inst"]["S"])))
    else:
        print("   inst judge %.3f" % res["inst"]["S_judge"])
    for n in names:
        if n in res:
            kw = float(ev[n]["S"]) if n in ev and ev[n].get("S", "") != "" else float("nan")
            print("   %-14s judge %.3f  keyword %.3f" % (n, res[n]["S_judge"], kw))
