import csv, json, os, sys
import numpy as np
base = sys.argv[1]
runs = [("qwen3-8b_seed0_pull/qwen3-8b_seed0", "Qwen"), ("qwen3-8b_seed1_pull/qwen3-8b_seed1", "Qwen"), ("llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "Llama"), ("llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "Llama"), ("qwen30_sweeps_pull/qwen3-8b_seed0_h30", "Qwen30"), ("gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0", "Gemma")]


def pav(x, y):
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o].astype(float)
    v = list(ys)
    w = [1.0] * len(v)
    idx = [[i] for i in range(len(v))]
    i = 0
    while i < len(v) - 1:
        if v[i] > v[i + 1]:
            nv = (v[i] * w[i] + v[i + 1] * w[i + 1]) / (w[i] + w[i + 1])
            v[i] = nv
            w[i] = w[i] + w[i + 1]
            idx[i] = idx[i] + idx[i + 1]
            del v[i + 1], w[i + 1], idx[i + 1]
            if i > 0:
                i = i - 1
        else:
            i = i + 1
    fx = np.empty(len(ys))
    for val, ii in zip(v, idx):
        fx[ii] = val
    return xs, fx


def predict(xs, fx, q):
    return np.interp(q, xs, fx)


def spear(a, b):
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable")
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable")
    return float(np.corrcoef(ra, rb)[0, 1])


rows = []
for r, fam in runs:
    d = os.path.join(base, r)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))["results"]
    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    si, sf = jd["inst"]["S_judge"], jd["F10"]["S_judge"]
    for a in an["arms"]:
        n = a["name"]
        if n not in jd or jd[n].get("S_judge") is None:
            continue
        if a.get("pred_F") is None or a.get("T_recovery") is None:
            continue
        rows.append({"run": r.split("/")[1], "fam": fam, "arm": n, "kind": a["kind"], "y": (jd[n]["S_judge"] - sf) / (si - sf),
                     "pred_F": a["pred_F"], "pred_IG": a.get("pred_IG") if a.get("pred_IG") is not None else np.nan, "T_rec": a["T_recovery"], "edit": a.get("edit_removed") if a.get("edit_removed") is not None else np.nan})
print("points", len(rows), {f: sum(1 for x in rows if x["fam"] == f) for f in ("Qwen", "Llama", "Qwen30", "Gemma")})
fams = ["Qwen", "Llama", "Gemma", "Qwen30"]
for feat in ("pred_F", "pred_IG", "T_rec", "edit"):
    out = []
    for hold in fams:
        tr = [x for x in rows if x["fam"] != hold and np.isfinite(x[feat])]
        te = [x for x in rows if x["fam"] == hold and np.isfinite(x[feat])]
        xs, fx = pav(np.array([x[feat] for x in tr]), np.array([x["y"] for x in tr]))
        p = predict(xs, fx, np.array([x[feat] for x in te]))
        y = np.array([x["y"] for x in te])
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        mae = float(np.abs(y - p).mean())
        out.append("%s R2=%.2f MAE=%.2f rho=%.2f n=%d" % (hold, r2, mae, spear(np.array([x[feat] for x in te]), y), len(te)))
    print(feat, " | ".join(out))
print("---- strict families (Qwen incl 30%), plus same-arm baseline and keyword scorer")
for x in rows:
    x["fam3"] = "Qwen" if x["fam"] in ("Qwen", "Qwen30") else x["fam"]
for r, fam in runs:
    d = os.path.join(base, r)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))["results"]
    ki, kf = jd["inst"].get("S_regex_same_prompts"), jd["F10"].get("S_regex_same_prompts")
    for x in rows:
        if x["run"] == r.split("/")[1]:
            k = jd[x["arm"]].get("S_regex_same_prompts")
            x["yk"] = (k - kf) / (ki - kf) if k is not None and ki is not None else np.nan


def evalf(feat, ykey, groupkey, groups):
    res = []
    for hold in groups:
        tr = [x for x in rows if x[groupkey] != hold and np.isfinite(x[feat]) and np.isfinite(x[ykey])]
        te = [x for x in rows if x[groupkey] == hold and np.isfinite(x[feat]) and np.isfinite(x[ykey])]
        xs, fx = pav(np.array([x[feat] for x in tr]), np.array([x[ykey] for x in tr]))
        p = predict(xs, fx, np.array([x[feat] for x in te]))
        y = np.array([x[ykey] for x in te])
        res.append((hold, 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), float(np.abs(y - p).mean())))
    return res


def samearm(ykey, groupkey, groups):
    res = []
    for hold in groups:
        te = [x for x in rows if x[groupkey] == hold and np.isfinite(x[ykey])]
        p, y = [], []
        for x in te:
            o = [z[ykey] for z in rows if z[groupkey] != hold and z["arm"] == x["arm"] and np.isfinite(z[ykey])]
            if o:
                p.append(np.mean(o))
                y.append(x[ykey])
        p, y = np.array(p), np.array(y)
        res.append((hold, 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum(), float(np.abs(y - p).mean())))
    return res


fmt = lambda res: " | ".join("%s R2=%.2f MAE=%.2f" % t for t in res)
G3 = ["Qwen", "Llama", "Gemma"]
for ykey in ("y", "yk"):
    print("scorer", "judge" if ykey == "y" else "keyword")
    for feat in ("T_rec", "pred_F", "pred_IG", "edit"):
        print("  ", feat, fmt(evalf(feat, ykey, "fam3", G3)))
    print("   same-arm-mean", fmt(samearm(ykey, "fam3", G3)))
RUNS = sorted(set(x["run"] for x in rows))
print("leave-one-run-out, judge")
for feat in ("T_rec", "pred_F", "edit"):
    print("  ", feat, fmt(evalf(feat, "y", "run", RUNS)))
print("   same-arm-mean", fmt(samearm("y", "run", RUNS)))
print("kinds", sorted(set(x["kind"] for x in rows)))
print("---- leave-one-kind-out and doubly held-out (kind x family)")
fam_of_kind = {"cause_hard": "topk", "cause_ratio": "ratio", "first_order_ratio": "ratio", "first_order": "topk", "cause_soft": "soft", "cause_soft_edit": "soft", "optimal_shrink": "opt", "optimal_shrink_fo": "opt", "locus": "locus", "magnitude": "uniform_or_mag", "random": "random", "small_energy": "small", "small_energy_pos": "small"}
for x in rows:
    x["kg"] = fam_of_kind.get(x["kind"], x["kind"])
KG = sorted(set(x["kg"] for x in rows))
print("kind groups", {k: sum(1 for x in rows if x["kg"] == k) for k in KG})
for ykey in ("y", "yk"):
    for feat in ("T_rec", "pred_F", "edit"):
        r = evalf(feat, ykey, "kg", KG)
        allp, ally = [], []
        print(ykey, feat, " | ".join("%s %.2f/%.2f" % (h, a, m) for h, a, m in r))
def double(feat, ykey):
    P, Y = [], []
    for hk in KG:
        for hf in G3:
            tr = [x for x in rows if x["kg"] != hk and x["fam3"] != hf and np.isfinite(x[feat]) and np.isfinite(x[ykey])]
            te = [x for x in rows if x["kg"] == hk and x["fam3"] == hf and np.isfinite(x[feat]) and np.isfinite(x[ykey])]
            if not te:
                continue
            xs, fx = pav(np.array([x[feat] for x in tr]), np.array([x[ykey] for x in tr]))
            P += list(predict(xs, fx, np.array([x[feat] for x in te])))
            Y += [x[ykey] for x in te]
    P, Y = np.array(P), np.array(Y)
    return 1 - ((Y - P) ** 2).sum() / ((Y - Y.mean()) ** 2).sum(), float(np.abs(Y - P).mean()), len(Y)
for ykey in ("y", "yk"):
    for feat in ("T_rec", "pred_F", "pred_IG", "edit"):
        print("double held-out", ykey, feat, "R2=%.2f MAE=%.2f n=%d" % double(feat, ykey))
print("---- double held-out restricted to edit size <= 10%, and per scorer")
keep = [x for x in rows if np.isfinite(x["edit"]) and x["edit"] <= 0.105]
full = rows
rows = keep
for ykey in ("y", "yk"):
    for feat in ("T_rec", "pred_F", "edit"):
        print("<=10%", ykey, feat, "R2=%.2f MAE=%.2f n=%d" % double(feat, ykey))
rows = full
