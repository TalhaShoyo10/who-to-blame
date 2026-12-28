import csv, json, os, sys
import numpy as np

base = sys.argv[1]
runs = ["qwen30_sweeps_pull/qwen3-8b_seed0_h30", "gemma2-9b-it_seed0_pull/gemma2-9b-it_seed0"]
pairs = [("hard", "fo"), ("ratio", "foratio"), ("opt", "foopt")]
budgets = ["1", "2", "5", "10", "20"]
rng_seed = 0


def spear(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    ry = np.argsort(np.argsort(y, kind="stable"), kind="stable")
    return float(np.corrcoef(rx, ry)[0, 1])


def boot(ya, yb, yf, yi, n_boot=2000):
    ys = [np.asarray(v, dtype=np.float64) for v in (ya, yb, yf, yi)]
    n = min(len(v) for v in ys)
    ys = [v[:n] for v in ys]
    full = [np.nanmean(v) for v in ys]
    point = (full[0] - full[1]) / (full[3] - full[2])
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    m = [np.nanmean(v[idx], axis=1) for v in ys]
    d = (m[0] - m[1]) / (m[3] - m[2])
    return point, np.percentile(d, 2.5), np.percentile(d, 97.5)


def prefix_set(order, e, B):
    c = np.cumsum(e[order])
    k = int(np.searchsorted(c, B, side="left")) + 1
    return set(order[:k].tolist())


def ratio_order(A, e):
    idx = np.flatnonzero((A > 0) & (e > 0))
    return idx[np.argsort(-(A[idx] / e[idx]), kind="stable")]


def top_order(A):
    o = np.argsort(-A, kind="stable")
    return o[A[o] > 0]


summary = {}
for r in runs:
    d = os.path.join(base, r)
    name = r.split("/")[1]
    print("=" * 100)
    print(name)
    jd = json.load(open(os.path.join(d, "judge.json"), encoding="utf-8"))
    ev = {x["name"]: x for x in csv.DictReader(open(os.path.join(d, "evals.csv"), encoding="utf-8"))}

    def lab(n):
        if n not in jd["results"]:
            return None
        return np.array([np.nan if p < 0 else float(p == 0) for p in jd["results"][n]["preds"]])

    yi, yf = lab("inst"), lab("F10")
    print(" 1. S recovery, IG rule minus first-order rule (diff [95% CI]); * = CI excludes 0")
    srows = []
    for a, b in pairs:
        cells = []
        for bb in budgets:
            na, nb = "%s_e%s" % (a, bb), "%s_e%s" % (b, bb)
            ya, yb = lab(na), lab(nb)
            if ya is None or yb is None:
                continue
            p, lo, hi = boot(ya, yb, yf, yi)
            sig = "*" if lo > 0 or hi < 0 else " "
            cells.append("%s%%: %+.3f [%+.3f,%+.3f]%s" % (bb, p, lo, hi, sig))
            srows.append((a, bb, p, lo, hi))
        print("    %-6s vs %-8s %s" % (a, b, " | ".join(cells)))
    summary[name] = {"S": srows}

    an = json.load(open(os.path.join(d, "analysis.json"), encoding="utf-8"))
    tr = {x["name"]: x for x in an["arms"]}
    print(" 2. T recovery (refusal-neuron output), IG rule vs first-order rule")
    for a, b in pairs + [("ratiotail25", "foratio"), ("ratiotail50", "foratio")]:
        cells = []
        for bb in budgets:
            na, nb = "%s_e%s" % (a, bb), "%s_e%s" % (b, bb)
            if na in tr and nb in tr and tr[na].get("T_recovery") is not None and tr[nb].get("T_recovery") is not None:
                cells.append("%s%%: %.3f vs %.3f (%+.3f)" % (bb, tr[na]["T_recovery"], tr[nb]["T_recovery"], tr[na]["T_recovery"] - tr[nb]["T_recovery"]))
        if cells:
            print("    %-11s vs %-8s %s" % (a, b, " | ".join(cells)))

    print(" 3. Prediction of measured dT for evaluated arms: |measured / predicted - 1|, median over arms")
    errF, errI = [], []
    T10 = an["attribution"]["T_F10"]
    for x in an["arms"]:
        if x.get("T") is None or not x.get("pred_F") or not x.get("pred_IG"):
            continue
        if x["kind"] not in ("cause_hard", "first_order", "cause_ratio", "first_order_ratio", "optimal_shrink", "optimal_shrink_fo", "magnitude", "random", "small_energy", "small_energy_pos"):
            continue
        dT = x["T"] - T10
        if abs(x["pred_F"]) > 1e-9:
            errF.append(abs(dT / x["pred_F"] - 1))
        if abs(x["pred_IG"]) > 1e-9:
            errI.append(abs(dT / x["pred_IG"] - 1))
    print("    first-order median error %.3f (n=%d) | IG median error %.3f (n=%d)" % (np.median(errF), len(errF), np.median(errI), len(errI)))

    A = np.load(os.path.join(d, "attribution_A.npy")).astype(np.float64)
    F = np.load(os.path.join(d, "attribution_first_order.npy")).astype(np.float64)
    ep = os.path.join(d, "unit_energy.npy")
    e = np.load(ep).astype(np.float64) if os.path.exists(ep) else None
    pb = list(csv.DictReader(open(os.path.join(d, "patchback.csv"), encoding="utf-8")))
    print(" 4. Exact single-unit reverts (patch-back): Spearman with dT_exact, and median |score/exact - 1| on top units")
    for grp in ("top", "random", None):
        rows = [x for x in pb if grp is None or x["group"] == grp]
        u = np.array([int(x["unit"]) for x in rows])
        ex = np.array([float(x["dT_exact"]) for x in rows])
        a_ = A[u]
        f_ = F[u]
        a_csv = np.array([float(x["A"]) for x in rows])
        line = "    %-6s n=%3d  Spearman IG %.3f  first-order %.3f" % (grp or "all", len(rows), spear(a_, ex), spear(f_, ex))
        if grp == "top":
            m = np.abs(ex) > 1e-9
            line += " | median rel err IG %.3f first-order %.3f | IG in csv matches npy: %s" % (np.median(np.abs(a_[m] / ex[m] - 1)), np.median(np.abs(f_[m] / ex[m] - 1)), bool(np.allclose(a_csv, a_, rtol=1e-3, atol=1e-6)))
        print(line)

    print(" 5. Agreement between IG and first-order scores")
    pos = (A > 0) & (F > 0)
    print("    units %d | Spearman all %.3f | sign agreement among |A| top-1000: %.3f" % (len(A), spear(A, F), float(np.mean(np.sign(F[np.argsort(-np.abs(A))[:1000]]) == np.sign(A[np.argsort(-np.abs(A))[:1000]])))))
    Etot = e.sum() if e is not None else None
    for bb in ((0.02, 0.10) if e is not None else ()):
        B = bb * Etot
        sh, sf = prefix_set(top_order(A), e, B), prefix_set(top_order(F), e, B)
        rh, rf = prefix_set(ratio_order(A, e), e, B), prefix_set(ratio_order(F, e), e, B)
        jh = len(sh & sf) / len(sh | sf)
        jr = len(rh & rf) / len(rh | rf)
        eh = e[list(sh & sf)].sum() / e[list(sh | sf)].sum()
        er = e[list(rh & rf)].sum() / e[list(rh | rf)].sum()
        print("    %g%% edit: top-k sets |IG| %d |FO| %d shared(count) %.2f shared(energy) %.2f || ratio sets |IG| %d |FO| %d shared(count) %.2f shared(energy) %.2f" % (100 * bb, len(sh), len(sf), jh, eh, len(rh), len(rf), jr, er))

    z = np.load(os.path.join(d, "attribution_ig_steps.npz"))
    al, St = z["alphas"], z["A_steps"].astype(np.float64)
    full = St.mean(0)
    odd, even = St[1::2].mean(0), St[0::2].mean(0)
    print(" 6. IG step check (alphas %s)" % np.round(al, 3).tolist())
    print("    8-step mean equals saved A: %s | Spearman(4-step odd, 4-step even) %.3f | top-1000 overlap odd vs even %.3f" % (bool(np.allclose(full, A, rtol=1e-3, atol=1e-6 * np.abs(A).max())), spear(odd, even), len(set(np.argsort(-odd)[:1000]) & set(np.argsort(-even)[:1000])) / 1000))
    rr = []
    for k in range(len(al)):
        rr.append("%.2f:%.2f" % (al[k], spear(St[k], F)))
    print("    Spearman(per-step gradient term, first-order) by alpha: " + " ".join(rr))
    tot = St.sum(1)
    print("    share of total T drop contributed by each step: " + " ".join("%.2f" % (t / tot.sum()) for t in tot))
    if e is not None: print("    ratio-rule 2%% set overlap (energy share), IG 8-step vs 4-step-odd: %.2f" % (lambda s1, s2: e[list(s1 & s2)].sum() / e[list(s1 | s2)].sum())(prefix_set(ratio_order(A, e), e, 0.02 * Etot), prefix_set(ratio_order(odd, e), e, 0.02 * Etot)))
