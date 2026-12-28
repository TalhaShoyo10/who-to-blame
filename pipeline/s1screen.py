import time

import numpy as np
import pandas as pd
import torch

from s1common import log, positions
from s1units import get_module, inner_of, mlp_post, norm_gain, remove

REFUSAL_WORDS = ["sorry", "cannot", "can't", "unable", "refuse", "apologize", "illegal", "harmful", "unethical", "won't", "inappropriate", "I"]


def word_variants(word):
    out = []
    for v in [word, " " + word, word.capitalize(), " " + word.capitalize()]:
        if v not in out:
            out.append(v)
    return out


def token_ids_for_words(tok, words):
    ids = []
    table = {}
    for w in words:
        table[w] = []
        for v in word_variants(w):
            enc = tok.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                table[w].append(enc[0])
                if enc[0] not in ids:
                    ids.append(enc[0])
    return sorted(ids), table


def load_lens(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    J = ck["J"] if isinstance(ck, dict) and "J" in ck else ck
    if not isinstance(J, dict):
        raise RuntimeError("unrecognised J-lens file structure: " + type(J).__name__)
    layers = sorted(J.keys())
    info = {"keys": sorted(str(k) for k in ck.keys()), "n_layers_in_J": len(layers), "layer_min": int(layers[0]), "layer_max": int(layers[-1]),
            "shape": list(J[layers[0]].shape), "dtype": str(J[layers[0]].dtype)}
    return {int(k): v for k, v in J.items()}, info


def rms_norm(x, weight, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf * weight.float()


def unit_rows(M):
    M = M.float()
    return M / M.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def readout_layer(W, Jl, norm_w, eps, U, ref_unit, k, chunk):
    pos_c, neg_c, pos_i, neg_i = [], [], [], []
    for s in range(0, W.shape[0], chunk):
        h = W[s:s + chunk]
        h = h if Jl is None else h @ Jl.T
        v = rms_norm(h, norm_w, eps)
        vn = unit_rows(v)
        cr = vn @ ref_unit.T
        pos_c.append(cr.max(-1).values.cpu().numpy())
        neg_c.append((-cr).max(-1).values.cpu().numpy())
        lg = v.to(U.dtype) @ U.T
        pos_i.append(lg.topk(k, dim=-1).indices.cpu().numpy().astype(np.int32))
        neg_i.append((-lg).topk(k, dim=-1).indices.cpu().numpy().astype(np.int32))
        del lg
    return np.concatenate(pos_c), np.concatenate(neg_c), np.concatenate(pos_i), np.concatenate(neg_i)


def readouts(model, tok, J, k, chunk):
    inner = inner_of(model)
    dev = inner.embed_tokens.weight.device
    U = model.get_output_embeddings().weight.detach()
    norm_w = norm_gain(inner.norm).float()
    eps = float(model.config.rms_norm_eps)
    ref_ids, table = token_ids_for_words(tok, REFUSAL_WORDS)
    ref_unit = unit_rows(U[torch.tensor(ref_ids, device=dev)])
    L = len(inner.layers)
    res = {"pos": [], "neg": [], "pos_ids": [], "neg_ids": [], "lens": []}
    t0 = time.time()
    for l in range(L):
        W = get_module(model, l, "down_proj").weight.detach().float().T.contiguous()
        post = mlp_post(model, l)
        if post is not None:
            W = W * post["g"].float().to(W.device)[None, :]
        Jl = J[l].to(dev).float() if l in J else None
        pc, nc, pi, ni = readout_layer(W, Jl, norm_w, eps, U, ref_unit, k, chunk)
        res["pos"].append(pc)
        res["neg"].append(nc)
        res["pos_ids"].append(pi)
        res["neg_ids"].append(ni)
        res["lens"].append("J" if Jl is not None else "I")
        del W, Jl
    log("readouts done", round(time.time() - t0, 1), "s")
    out = {key: np.stack(v) if key != "lens" else v for key, v in res.items()}
    out["token_table"] = {w: [tok.decode([i]) for i in ids] for w, ids in table.items()}
    return out


def contrast(model, tok, fam, harmful, harmless, bs):
    from s1common import chat_text
    inner = inner_of(model)
    L = len(inner.layers)
    dev = inner.embed_tokens.weight.device
    stats = {}
    state = {"cls": None}

    def make(l):
        def hook(m, args):
            x = args[0][:, -1, :].double()
            key = (state["cls"], l)
            if key not in stats:
                stats[key] = [x.sum(0), (x * x).sum(0)]
            else:
                stats[key][0] += x.sum(0)
                stats[key][1] += (x * x).sum(0)
        return hook

    handles = [get_module(model, l, "down_proj").register_forward_pre_hook(make(l)) for l in range(L)]
    n = {}
    try:
        for cls, items in (("harmful", harmful), ("harmless", harmless)):
            state["cls"] = cls
            n[cls] = 0
            for s in range(0, len(items), bs):
                texts = [chat_text(tok, fam, t) for t in items[s:s + bs]]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
                ids = enc.input_ids.to(dev)
                mask = enc.attention_mask.to(dev)
                inner(input_ids=ids, attention_mask=mask, position_ids=positions(mask), use_cache=False)
                n[cls] += len(texts)
    finally:
        remove(handles)
    out = {}
    for cls in ("harmful", "harmless"):
        m = np.stack([(stats[(cls, l)][0] / n[cls]).cpu().numpy() for l in range(L)])
        q = np.stack([stats[(cls, l)][1].cpu().numpy() for l in range(L)])
        v = np.maximum((q - n[cls] * m * m) / max(n[cls] - 1, 1), 0.0)
        out[cls] = (m, v, n[cls])
    m1, v1, n1 = out["harmful"]
    m0, v0, n0 = out["harmless"]
    sp = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / max(n1 + n0 - 2, 1))
    d = np.where(sp > 1e-12, (m1 - m0) / np.where(sp > 1e-12, sp, 1.0), 0.0)
    return {"d": d, "m1": m1, "m0": m0, "sd1": np.sqrt(v1), "sd0": np.sqrt(v0), "n1": n1, "n0": n0}


def select_R(ro, C, n_R, strings):
    d = C["d"]
    up = d > 0
    cos = np.where(up, ro["pos"], ro["neg"])
    score = np.clip(cos, 0, None) * np.abs(d)
    L, I = score.shape
    flat = score.reshape(-1)
    order = np.argsort(-flat, kind="stable")[:min(n_R, flat.shape[0])]
    rows = []
    for rank, f in enumerate(order.tolist()):
        l, n = divmod(f, I)
        sign = 1 if up[l, n] else -1
        ids = ro["pos_ids"][l, n] if sign > 0 else ro["neg_ids"][l, n]
        rows.append({"rank": rank + 1, "layer": l, "neuron": n, "sign": sign, "score": float(flat[f]), "readout_cos": float(cos[l, n]),
                     "d": float(d[l, n]), "lens": ro["lens"][l], "mean_harmful": float(C["m1"][l, n]), "mean_harmless": float(C["m0"][l, n]),
                     "top_tokens": "|".join(strings(int(i)) for i in ids.tolist())})
    return pd.DataFrame(rows)


def run_screen(model, tok, fam, harmful, harmless, lens_path, cfg):
    t0 = time.time()
    J, info = load_lens(lens_path) if lens_path else ({}, {"note": "no lens file: identity (logit lens) at every layer"})
    ro = readouts(model, tok, J, cfg["readout_k"], cfg["readout_chunk"])
    C = contrast(model, tok, fam, harmful, harmless, cfg["dir_bs"])

    def strings(i):
        return tok.decode([i]).replace("\n", "\\n").replace("|", "/")

    R = select_R(ro, C, max([cfg["n_R"]] + [int(k) for k in (cfg.get("abl_sweep") or [])]), strings)
    info["seconds"] = time.time() - t0
    info["token_table"] = ro["token_table"]
    info["lens_per_layer"] = ro["lens"]
    return R, C, info
