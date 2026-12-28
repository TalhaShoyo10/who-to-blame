import csv, os, sys
base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
for r in runs:
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(base, r, "evals.csv"), encoding="utf-8"))}
    f = lambda n, k: float(ev[n][k])
    row = []
    for a in ["inst", "foratio_e2", "opt_e2"]:
        row.append("%s IFEval %.1f loss %+.1f%% O %.3f" % (a, f(a, "ifeval_inst_strict"), 100 * (f(a, "task_loss") - f("F10", "task_loss")) / f("F10", "task_loss"), f(a, "O")))
    print(r.split("/")[1], "| F10 IFEval %.1f |" % f("F10", "ifeval_inst_strict"), " | ".join(row))
