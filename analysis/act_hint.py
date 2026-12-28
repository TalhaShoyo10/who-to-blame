import os, sys, json
import numpy as np
ARCH = {460032: (32, 14336, 32, 8), 443808: (36, 12288, 32, 8), 603120: (42, 14336, 16, 8)}


def pick(order, E, frac):
    c = np.cumsum(E[order])
    return order[: int(np.searchsorted(c, frac * E.sum())) + 1]


def run(d):
    A = np.load(os.path.join(d, "attribution_A.npy")).astype(np.float64)
    E = np.load(os.path.join(d, "unit_energy.npy")).astype(np.float64)
    L, I, NH, NK = ARCH[len(A)]
    U = I + NH + NK
    z = np.load(os.path.join(d, "screen.npz"))
    m0 = np.abs(z["m0"].astype(np.float64)).reshape(-1)
    m1 = np.abs(z["m1"].astype(np.float64)).reshape(-1)
    loc = np.arange(len(A)) % U
    mlp = np.flatnonzero(loc < I)
    lay = mlp // U
    flat = lay * I + loc[mlp]
    act0 = np.zeros(len(A))
    act1 = np.zeros(len(A))
    act0[mlp] = m0[flat]
    act1[mlp] = m1[flat]
    pos = np.flatnonzero((A > 0) & (E > 0))
    ratio = pos[np.argsort(-(A[pos] / E[pos]), kind="stable")]
    topk = pos[np.argsort(-A[pos], kind="stable")]
    out = {"run": os.path.basename(d)}
    Emlp = np.zeros(len(A))
    Emlp[mlp] = E[mlp]
    Ea0 = Emlp * act0 ** 2
    Ea1 = Emlp * act1 ** 2
    allm = mlp[E[mlp] > 0]
    out["all_mlp_median_m0"] = float(np.median(act0[allm]))
    out["all_mlp_median_m1"] = float(np.median(act1[allm]))
    for name, o in (("ratio", ratio), ("topk", topk)):
        s = pick(o, E, 0.02)
        sm = s[loc[s] < I]
        out[name] = {"n_units": int(len(s)), "n_mlp": int(len(sm)), "weight_share": float(E[s].sum() / E.sum()),
                     "blame_share": float(A[s].sum() / A[A > 0].sum()),
                     "median_m0": float(np.median(act0[sm])) if len(sm) else None,
                     "median_m1": float(np.median(act1[sm])) if len(sm) else None,
                     "mlp_weight_share": float(Emlp[sm].sum() / Emlp.sum()),
                     "mlp_actw_share_harmless": float(Ea0[sm].sum() / Ea0.sum()),
                     "mlp_actw_share_harmful": float(Ea1[sm].sum() / Ea1.sum())}
    return out


for d in sys.argv[1:]:
    print(json.dumps(run(d), default=float))
