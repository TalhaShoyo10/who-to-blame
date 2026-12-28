import csv, json, os, sys
import numpy as np

base = sys.argv[1]
runs = ["qwen3-8b_seed0_pull/qwen3-8b_seed0", "qwen3-8b_seed1_pull/qwen3-8b_seed1", "llama3.1-8b-it_seed0_pull/llama3.1-8b-it_seed0", "llama3.1-8b-it_seed1_pull/llama3.1-8b-it_seed1", "qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
short = ["Qs0", "Qs1", "Ls0", "Ls1", "Q30", "G"]


def spear(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable")
    return float(np.corrcoef(rx, ry)[0, 1])


feat = {}
outc = {}
for r, s in zip(runs, short):
    d = os.path.join(base, r)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}
    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    tr = {x["name"]: x for x in an["arms"]}
    def S(n):
        res = jd["results"].get(n)
        return res["S_judge"] if res and res.get("S_judge") is not None else float(ev[n]["S"])
    si, sf = S("inst"), S("F10")
    rec = lambda n: (S(n) - sf) / (si - sf) if n in ev and ev[n].get("S", "") != "" else float("nan")
    trec = lambda n: tr[n]["T_recovery"] if n in tr and tr[n].get("T_recovery") is not None else float("nan")
    at = an["attribution"]
    th = an["theory"]
    Td = at["T_drop"]
    f = {}
    f["T drop / T inst"] = Td / at["T_inst"]
    f["S drop"] = si - sf
    for sc in ("first_order", "ig"):
        t = th[sc]
        f["%s sign factor (D+/Dnet)" % sc] = t["sign_factor"]
        f["%s size factor" % sc] = t["size_factor"]
        be = {round(x["energy"], 3): x for x in t["by_energy"]}
        for b in (0.02, 0.1):
            f["%s pred uniform T rec @%g%%" % (sc, 100 * b)] = be[b]["uniform"] / Td
            f["%s pred optimal T rec @%g%%" % (sc, 100 * b)] = be[b]["optimal_clipped"] / Td
            f["%s pred opt/uniform @%g%%" % (sc, 100 * b)] = be[b]["optimal_clipped"] / be[b]["uniform"]
    z = np.load(os.path.join(d, "spectrum.npz"))
    prs, top2, ens = [], [], []
    for k in z.files:
        sv = z[k].astype(np.float64)
        e2 = sv ** 2
        if e2.sum() <= 0:
            continue
        prs.append(e2.sum() ** 2 / (e2 ** 2).sum())
        top2.append(np.sort(e2)[::-1][:2].sum() / e2.sum())
        ens.append(e2.sum())
    ens = np.array(ens)
    f["spectral participation ratio (energy-wtd)"] = float(np.sum(np.array(prs) * ens) / ens.sum())
    f["spectral top-2 energy share (energy-wtd)"] = float(np.sum(np.array(top2) * ens) / ens.sum())
    A = np.load(os.path.join(d, "attribution_A.npy")).astype(np.float64)
    F = np.load(os.path.join(d, "attribution_first_order.npy")).astype(np.float64)
    for nm, X in (("IG", A), ("FO", F)):
        p = np.sort(np.clip(X, 0, None))[::-1]
        f["%s share of + score in top 1%% units" % nm] = p[: max(1, len(p) // 100)].sum() / p.sum()
        f["%s net/positive" % nm] = X.sum() / p.sum()
    f["R-own share top-1000"] = at["R_own_share_top"]
    f["attention share of top A mass"] = at["attn_share_top_A"]
    f["median layer top / n layers"] = at["median_layer_top"] / len(at["per_layer_top_count"])
    f["median layer R / n layers"] = at["median_layer_R"] / len(at["per_layer_top_count"])
    f["completeness"] = at["completeness_ratio"]
    v = an["validity"]
    f["patch-back Spearman all"] = v["spearman_all"]
    f["group exact/sum A"] = v["group_exact_over_sumA_median"]
    dm = an["damage"]
    pass
    f["Spearman(IG, FO)"] = at["spearman_A_vs_first_order"]
    f["Spearman(IG, energy)"] = at["spearman_A_vs_energy"]
    feat[s] = f
    o = {}
    for n in ("uniformd_e2", "uniformd_e10", "uniform_e10", "svd_e2", "svd_e10", "locus_e10", "random_e10_d0", "hard_e2", "fo_e2", "ratio_e1", "foratio_e1", "ratio_e2", "foratio_e2", "foopt_e2", "softd_e10", "small_e10", "smallpos_e10"):
        o["S " + n] = rec(n)
    for n in ("uniformd_e2", "uniformd_e10", "svd_e10", "locus_e10", "random_e10_d0", "foratio_e2", "foopt_e2", "ratio_e2", "opt_e2"):
        o["T " + n] = trec(n)
    pts = [(x["T_recovery"], rec(x["name"])) for x in an["arms"] if x.get("T_recovery") is not None and x["name"] in ev and ev[x["name"]].get("S", "") != ""]
    pts = [(t, y) for t, y in pts if np.isfinite(y)]
    thr = [t for t, y in sorted(pts) if y >= 0.9]
    o["min T recovery reaching S>=0.9"] = min(thr) if thr else float("nan")
    o["S per unit T (slope below T=0.5)"] = float(np.polyfit([t for t, y in pts if t < 0.5], [y for t, y in pts if t < 0.5], 1)[0])
    outc[s] = o

def show(dct, title):
    keys = list(next(iter(dct.values())).keys())
    print(title)
    print("%-45s " % "" + " ".join("%8s" % s for s in short))
    for k in keys:
        print("%-45s " % k + " ".join("%8.3f" % dct[s][k] if isinstance(dct[s][k], float) and np.isfinite(dct[s][k]) else "%8s" % "nan" for s in short))
    print()

show(feat, "PRE-REPAIR FEATURES")
show(outc, "MEASURED OUTCOMES")
print("Spearman across the 6 runs (|rho| >= 0.83 is p<0.05 for n=6; treat as hints only)")
targets = ["S uniformd_e2", "S uniformd_e10", "S svd_e10", "S locus_e10", "S random_e10_d0", "S hard_e2", "S foratio_e2", "S foratio_e1", "T uniformd_e10", "min T recovery reaching S>=0.9"]
fk = list(feat["Qs0"].keys())
for t in targets:
    y = [outc[s][t] for s in short]
    if not all(np.isfinite(y)):
        continue
    res = sorted(((spear([feat[s][k] for s in short], y), k) for k in fk), key=lambda z: -abs(z[0]))
    print("%-34s " % t + " | ".join("%s %+.2f" % (k, c) for c, k in res[:4]))
print()
print("Hybrid: first-order predicted uniform T recovery at 10% divided by the T recovery behaviour needs (S>=0.9)")
hy = [feat[s]["first_order pred uniform T rec @10%"] / outc[s]["min T recovery reaching S>=0.9"] for s in short]
mu = [outc[s]["S uniformd_e10"] for s in short]
print("  " + " ".join("%s %.3f" % (s, h) for s, h in zip(short, hy)))
print("  Spearman with measured uniform S recovery at 10%%: %.2f; first-order forecast alone: %.2f; spectral top-2 share: %.2f" % (spear(hy, mu), spear([feat[s]["first_order pred uniform T rec @10%"] for s in short], mu), spear([feat[s]["spectral top-2 energy share (energy-wtd)"] for s in short], mu)))
sv = [outc[s]["S svd_e10"] for s in short]
print("  spectral repair (svd_e10) vs spectral top-2 share: %.2f; vs participation ratio: %.2f" % (spear([feat[s]["spectral top-2 energy share (energy-wtd)"] for s in short], sv), spear([feat[s]["spectral participation ratio (energy-wtd)"] for s in short], sv)))
