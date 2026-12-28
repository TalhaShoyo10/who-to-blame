import os, sys, csv, json
import numpy as np

ARCH = {460032: ("Llama-3.1-8B", 32, 14336, 32, 8), 443808: ("Qwen3-8B", 36, 12288, 32, 8), 603120: ("Gemma-2-9B", 42, 14336, 16, 8)}
GATES = {"Llama-3.1-8B": [(12, 6), (13, 31), (11, 24)], "Gemma-2-9B": [(23, 5), (24, 6), (19, 13)], "Qwen3-8B": []}
BANDS = {"Llama-3.1-8B": (10, 13), "Gemma-2-9B": (19, 24)}


def rank_of(x, i):
    return int((x > x[i]).sum()) + 1


def report(d):
    A = np.load(d + "/attribution_A.npy")
    F = np.load(d + "/attribution_first_order.npy")
    E = np.load(d + "/unit_energy.npy") if os.path.exists(d + "/unit_energy.npy") else None
    name, L, I, NH, NK = ARCH[len(A)]
    U = I + NH + NK
    local = np.tile(np.arange(U), L)
    layer = np.repeat(np.arange(L), U)
    is_head = (local >= I) & (local < I + NH)
    is_attn = local >= I
    pb = {}
    f = open(d + "/patchback.csv")
    for r in csv.DictReader(f):
        pb[int(r["unit"])] = float(r["dT_exact"])
    f.close()
    tot = A.sum()
    ratio = None if E is None else A / np.maximum(E, 1e-30)
    out = {"run": d.split("/")[-1], "model": name, "units": int(len(A)), "q_head_units": int(is_head.sum())}
    heads = np.where(is_head)[0]
    head_order = heads[np.argsort(-A[heads])]
    head_rank = {int(u): k + 1 for k, u in enumerate(head_order)}
    gl = []
    for l, h in GATES[name]:
        u = l * U + I + h
        gl.append({"head": "L%dH%d" % (l, h), "IG_rank": rank_of(A, u), "FO_rank": rank_of(F, u), "ratio_rank": None if ratio is None else rank_of(ratio, u), "rank_among_heads": head_rank[u], "share_of_blame": round(float(A[u] / tot), 4), "exact_revert_share": None if u not in pb else round(pb[u] / tot, 4)})
    out["gate_heads"] = gl
    top = np.argsort(-A)[:100]
    out["top100_attention_units"] = int(is_attn[top].sum())
    out["attention_share_of_all_units"] = round(float(is_attn.sum() / len(A)), 4)
    out["attention_share_of_total_energy"] = None if E is None else round(float(E[is_attn].sum() / E.sum()), 3)
    out["top100_attention_blame_share"] = round(float(A[top][is_attn[top]].sum() / A[top].sum()), 2)
    tl = layer[top][is_attn[top]]
    out["top100_attention_layers_median"] = float(np.median(tl)) if len(tl) else None
    cnt = np.bincount(tl, minlength=L)
    out["top100_attention_busiest_layers"] = [[int(k), int(cnt[k])] for k in np.argsort(-cnt)[:4] if cnt[k] > 0]
    if GATES[name]:
        lo, hi = BANDS[name]
        band = is_attn & (layer >= lo) & (layer <= hi)
        out["band_layers"] = [lo, hi]
        out["band_share_of_attention_units"] = round(float(band.sum() / is_attn.sum()), 3)
        out["band_share_of_total_energy"] = None if E is None else round(float(E[band].sum() / E.sum()), 3)
        out["band_units_in_top100"] = int(band[top].sum())
        out["band_blame_share_in_top100"] = round(float(A[top][band[top]].sum() / A[top].sum()), 2)
    return out


for d in sys.argv[1:]:
    print(json.dumps(report(d), default=float))
