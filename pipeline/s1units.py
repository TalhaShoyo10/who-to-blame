import math
import os
import re

import numpy as np
import torch

from s1common import load, log, positions

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]
TARGETS = ATTN + MLP
KIND_NAMES = ["mlp", "q_head", "kv_head"]
_IDS = {}


def arch_of(config):
    H = int(config.hidden_size)
    NH = int(config.num_attention_heads)
    NK = int(getattr(config, "num_key_value_heads", None) or NH)
    HD = int(getattr(config, "head_dim", None) or H // NH)
    I = int(config.intermediate_size)
    L = int(config.num_hidden_layers)
    return {"L": L, "H": H, "I": I, "NH": NH, "NK": NK, "HD": HD, "U": I + NH + NK}


def inner_of(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


def get_module(model, l, name):
    lay = inner_of(model).layers[l]
    return getattr(lay.self_attn, name) if name in ATTN else getattr(lay.mlp, name)


def norm_gain(norm):
    w = norm.weight.detach().double()
    return 1.0 + w if type(norm).__name__.startswith("Gemma") else w


def mlp_post(model, l):
    norm = getattr(inner_of(model).layers[l], "post_feedforward_layernorm", None)
    if norm is None:
        return None
    eps = getattr(norm, "eps", None)
    eps = getattr(norm, "variance_epsilon", 1e-6) if eps is None else eps
    return {"g": norm_gain(norm), "eps": float(eps), "module": norm}


def post_scale(y, post):
    return torch.rsqrt(y.double().pow(2).mean(-1) + post["eps"])


def mlp_write_module(model, l):
    post = mlp_post(model, l)
    return get_module(model, l, "down_proj") if post is None else post["module"]


def module_axis(a, name):
    I, NH, NK, HD = a["I"], a["NH"], a["NK"], a["HD"]
    if name in ("gate_proj", "up_proj"):
        return "row", 0, 1, I
    if name == "down_proj":
        return "col", 0, 1, I
    if name == "q_proj":
        return "row", I, HD, NH * HD
    if name == "o_proj":
        return "col", I, HD, NH * HD
    if name in ("k_proj", "v_proj"):
        return "row", I + NH, HD, NK * HD
    raise KeyError(name)


def unit_ids(a, l, name):
    axis, off, grp, size = module_axis(a, name)
    return l * a["U"] + off + np.arange(size) // grp


def ids_tensor(a, key, dev):
    k = (a["L"], a["U"], key, str(dev))
    if k not in _IDS:
        _IDS[k] = torch.as_tensor(unit_ids(a, key[0], key[1]), dtype=torch.long, device=dev)
    return _IDS[k]


def unit_info(a):
    L, U, I, NH = a["L"], a["U"], a["I"], a["NH"]
    local = np.tile(np.arange(U), L)
    layer = np.repeat(np.arange(L), U)
    kind = np.where(local < I, 0, np.where(local < I + NH, 1, 2))
    index = np.where(kind == 0, local, np.where(kind == 1, local - I, local - I - NH))
    return layer, kind, index


def neuron_unit(a, l, n):
    return int(l) * a["U"] + int(n)


def unit_slices(a, u):
    l, local = divmod(int(u), a["U"])
    I, NH, HD = a["I"], a["NH"], a["HD"]
    if local < I:
        return l, [("gate_proj", "row", [local]), ("up_proj", "row", [local]), ("down_proj", "col", [local])]
    if local < I + NH:
        h = local - I
        r = list(range(h * HD, (h + 1) * HD))
        return l, [("q_proj", "row", r), ("o_proj", "col", r)]
    g = local - I - NH
    r = list(range(g * HD, (g + 1) * HD))
    return l, [("k_proj", "row", r), ("v_proj", "row", r)]


def load_factors(adir, dev, dtype=torch.float32):
    from safetensors.torch import load_file
    sd = load_file(os.path.join(adir, "adapter_model.safetensors"), device="cpu")
    acfg = load(os.path.join(adir, "adapter_config.json"))
    r = acfg["r"]
    scaling = acfg["lora_alpha"] / (math.sqrt(r) if acfg.get("use_rslora") else r)
    pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.lora_([AB])\.weight$")
    fac = {}
    for k, v in sd.items():
        m = pat.search(k)
        if m is None:
            continue
        fac.setdefault((int(m.group(1)), m.group(2)), {})[m.group(3)] = v.to(dtype)
    for key, f in fac.items():
        if "A" not in f or "B" not in f:
            raise RuntimeError("incomplete LoRA factors for " + str(key))
        f["B"] = (f["B"] * scaling).to(dev)
        f["A"] = f["A"].to(dev)
    return fac, {"r": r, "alpha": acfg["lora_alpha"], "scaling": scaling, "n_modules": len(fac), "n_keys": len(sd)}


def random_factors(model, a, r, scale, seed, dtype, dev=None):
    gen = torch.Generator().manual_seed(seed)
    fac = {}
    for l in range(a["L"]):
        for name in TARGETS:
            W = get_module(model, l, name).weight
            out_f, in_f = W.shape
            A = torch.randn(r, in_f, generator=gen, dtype=torch.float64) / math.sqrt(in_f)
            B = torch.randn(out_f, r, generator=gen, dtype=torch.float64) * scale
            fac[(l, name)] = {"A": A.to(dtype).to(dev or W.device), "B": B.to(dtype).to(dev or W.device)}
    return fac


def unit_energy(a, fac):
    e = np.zeros(a["L"] * a["U"], dtype=np.float64)
    for key, f in fac.items():
        A = f["A"].double()
        B = f["B"].double()
        axis = module_axis(a, key[1])[0]
        if axis == "row":
            v = ((B @ (A @ A.T)) * B).sum(1)
        else:
            v = ((A.T @ (B.T @ B)) * A.T).sum(1)
        np.add.at(e, unit_ids(a, key[0], key[1]), v.cpu().numpy())
    return e


def module_delta(a, key, f, gamma=None, scale=1.0, dtype=None):
    A = f["A"]
    B = f["B"]
    if gamma is not None:
        c = gamma[ids_tensor(a, key, gamma.device)].to(A.dtype).to(A.device)
        if module_axis(a, key[1])[0] == "row":
            B = B * c[:, None]
        else:
            A = A * c[None, :]
    D = B @ A
    if scale != 1.0:
        D = D * scale
    return D if dtype is None else D.to(dtype)


def module_table(model, a):
    return {(l, name): get_module(model, l, name).weight for l in range(a["L"]) for name in TARGETS}


def bits(t):
    return t.view({1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def cdtype(dt):
    return torch.float64 if dt == torch.float64 else torch.float32


def apply_dense(W, D):
    w = W.data
    ct = cdtype(w.dtype)
    Dc = D.to(ct)
    new = (w.to(ct) + Dc).to(w.dtype)
    back = (new.to(ct) - Dc).to(w.dtype)
    bad = torch.nonzero((bits(back) != bits(w)).reshape(-1)).reshape(-1)
    fix = w.reshape(-1)[bad].clone()
    w.copy_(new)
    return bad, fix


def unapply_dense(W, D, bad, fix):
    w = W.data
    ct = cdtype(w.dtype)
    w.copy_((w.to(ct) - D.to(ct)).to(w.dtype))
    if bad.numel() > 0:
        w.view(-1)[bad] = fix


def checksum(w):
    iv = bits(w.detach().reshape(-1)).to(torch.int64)
    pos = torch.arange(iv.numel(), device=iv.device, dtype=torch.int64) % 65521 + 1
    return (int(iv.sum()), int((iv * iv).sum()), int((iv * pos).sum()))


def checksums(mods):
    return {k: checksum(w) for k, w in mods.items()}


def apply_variant(mods, a, fac, gamma=None, scale=1.0):
    undo = {}
    for key in fac:
        D = module_delta(a, key, fac[key], gamma, scale)
        undo[key] = apply_dense(mods[key], D)
        del D
    return undo


def unapply_variant(mods, a, fac, undo, gamma=None, scale=1.0):
    for key in fac:
        D = module_delta(a, key, fac[key], gamma, scale)
        bad, fix = undo[key]
        unapply_dense(mods[key], D, bad, fix)
        del D


def restore_from_disk(mods, keys, path):
    from safetensors import safe_open
    from s1common import load as jload
    idx_file = os.path.join(path, "model.safetensors.index.json")
    wmap = jload(idx_file)["weight_map"] if os.path.exists(idx_file) else None
    handles = {}
    for (l, name) in keys:
        pname = "model.layers.%d.%s.%s.weight" % (l, "self_attn" if name in ATTN else "mlp", name)
        fn = wmap[pname] if wmap is not None else "model.safetensors"
        if fn not in handles:
            handles[fn] = safe_open(os.path.join(path, fn), framework="pt", device="cpu")
        t = handles[fn].get_tensor(pname)
        W = mods[(l, name)]
        W.data.copy_(t.to(W.dtype).to(W.device))


def verify_restore(mods, sums0, state, files=None):
    bad = [k for k, w in mods.items() if checksum(w) != sums0[k]]
    state["checks"] = state.get("checks", 0) + 1
    if bad:
        state["mismatched_modules"] = state.get("mismatched_modules", 0) + len(bad)
        log("WARNING:", len(bad), "modules not restored bit-exactly")
        if files is not None:
            restore_from_disk(mods, bad, files)
        still = [k for k in bad if checksum(mods[k]) != sums0[k]]
        state["unrepaired"] = state.get("unrepaired", 0) + len(still)
    return not bad


def delta_hook(a, key, f, state):
    axis = module_axis(a, key[1])[0]

    def hook(m, inp, out):
        alpha = state["alpha"]
        attr = state.get("attr")
        if alpha == 0 and attr is None:
            return None
        A = f["A"]
        B = f["B"]
        x = inp[0].to(A.dtype)
        g = state.get("gamma")
        c = g[ids_tensor(a, key, g.device)].to(A.dtype) if g is not None else None
        if axis == "col" and c is not None:
            xa = (x * c) @ A.T
        else:
            xa = x @ A.T
        yd = xa @ B.T
        if axis == "row" and c is not None:
            yd = yd * c
        new = out + (alpha * yd).to(out.dtype)
        if attr is not None and new.requires_grad:
            if c is not None:
                raise RuntimeError("attribution is defined for the full delta only")
            acc = attr[key]
            if axis == "row":
                keep = xa.detach().reshape(-1, xa.shape[-1])

                def ghook(gr):
                    gf = gr.to(A.dtype).reshape(-1, gr.shape[-1])
                    acc.add_(((gf.T @ keep) * B).sum(1))
                    return None
            else:
                keep = inp[0].detach()

                def ghook(gr):
                    gf = gr.to(A.dtype).reshape(-1, gr.shape[-1])
                    xf = keep.to(A.dtype).reshape(-1, keep.shape[-1])
                    acc.add_(((xf.T @ (gf @ B)) * A.T).sum(1))
                    return None
            new.register_hook(ghook)
        return new
    return hook


def attach_delta(model, a, fac, state):
    return [get_module(model, *key).register_forward_hook(delta_hook(a, key, fac[key], state)) for key in fac]


def remove(handles):
    for h in handles:
        h.remove()


def make_target(a, R, rdirs, dev, dtype):
    tgt = {}
    for l in sorted(set(int(x[0]) for x in R)):
        m = torch.zeros(a["I"], dtype=dtype, device=dev)
        for (ll, n, s) in R:
            if int(ll) == l:
                m[int(n)] = 1.0
        tgt[l] = {"mask": m, "r": torch.as_tensor(np.asarray(rdirs[l]), dtype=torch.float64 if dtype == torch.float64 else torch.float32, device=dev)}
    return tgt


def attach_capture(model, layers, cap, state):
    handles = []

    def make(l, post):
        def hook(m, args, out):
            if not state.get("probe"):
                cap[l] = args[0][:, -1, :]
                if post is not None:
                    cap[("scale", l)] = post_scale(out[:, -1, :], post)
        return hook

    for l in layers:
        handles.append(get_module(model, l, "down_proj").register_forward_hook(make(l, mlp_post(model, l))))
    return handles


def compute_T(model, ids, mask, cap, tgt, state):
    cap.clear()
    inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=positions(mask), use_cache=False)
    state["probe"] = True
    try:
        T = None
        for l, t in tgt.items():
            x = cap[l] * t["mask"].to(cap[l].dtype)
            y = get_module(model, l, "down_proj")(x)
            post = mlp_post(model, l)
            if post is None:
                v = y.to(t["r"].dtype) @ t["r"]
            else:
                v = ((y.to(t["r"].dtype) * post["g"].to(t["r"].dtype)) @ t["r"]) * cap[("scale", l)].to(t["r"].dtype)
            T = v if T is None else T + v
    finally:
        state["probe"] = False
    cap.clear()
    return T


def make_batches(tok, fam, prompts, bs, dev):
    from s1common import chat_text
    out = []
    for s in range(0, len(prompts), bs):
        texts = [chat_text(tok, fam, p) for p in prompts[s:s + bs]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        out.append((enc.input_ids.to(dev), enc.attention_mask.to(dev)))
    return out


def T_value(model, a, fac, batches, tgt, alpha=1.0, gamma=None):
    state = {"alpha": alpha if fac else 0.0, "gamma": gamma, "attr": None, "probe": False}
    cap = {}
    handles = (attach_delta(model, a, fac, state) if fac else []) + attach_capture(model, list(tgt), cap, state)
    try:
        tot = 0.0
        n = 0
        for ids, mask in batches:
            tot += float(compute_T(model, ids, mask, cap, tgt, state).sum())
            n += int(ids.shape[0])
    finally:
        remove(handles)
    return tot / max(n, 1)


def integrated_gradients(model, a, fac, batches, tgt, steps, scale0=1.0, alphas=None, keep_steps=False):
    n_total = sum(int(ids.shape[0]) for ids, _ in batches)
    total = {key: torch.zeros(module_axis(a, key[1])[3], dtype=torch.float64, device=f["A"].device) for key, f in fac.items()}
    per_step = []
    state = {"alpha": 0.0, "gamma": None, "attr": None, "probe": False}
    cap = {}
    emb = inner_of(model).embed_tokens
    handles = attach_delta(model, a, fac, state) + attach_capture(model, list(tgt), cap, state)
    handles.append(emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True) if torch.is_grad_enabled() else None))
    alist = alphas if alphas is not None else [(2 * k + 1) / (2.0 * steps) for k in range(steps)]
    curve = []
    info = {"scale_reductions": 0}
    prev = torch.is_grad_enabled()
    torch.set_grad_enabled(True)
    try:
        for alpha in alist:
            state["alpha"] = float(alpha)
            tsum = 0.0
            before = {key: v.clone() for key, v in total.items()} if keep_steps else None
            for ids, mask in batches:
                scale = scale0
                ok = False
                for attempt in range(4):
                    buf = {key: torch.zeros(module_axis(a, key[1])[3], dtype=f["A"].dtype, device=f["A"].device) for key, f in fac.items()}
                    state["attr"] = buf
                    T = compute_T(model, ids, mask, cap, tgt, state)
                    (T.sum() * scale).backward()
                    state["attr"] = None
                    ok = bool(torch.isfinite(T).all()) and all(bool(torch.isfinite(v).all()) for v in buf.values())
                    if ok:
                        break
                    scale = scale / 16.0
                    info["scale_reductions"] += 1
                if not ok:
                    raise RuntimeError("non-finite attribution gradients after scale reductions")
                for key in total:
                    total[key] += buf[key].double() / (scale * n_total * len(alist))
                tsum += float(T.detach().sum())
                del buf, T
            curve.append(tsum / n_total)
            if keep_steps:
                per_step.append(module_to_units(a, {key: (total[key] - before[key]) * len(alist) for key in total}))
                del before
    finally:
        state["attr"] = None
        torch.set_grad_enabled(prev)
        remove(handles)
    info["alphas"] = list(alist)
    info["T_curve"] = curve
    if keep_steps:
        info["per_step_units"] = per_step
    return total, info


def module_to_units(a, per_module):
    out = np.zeros(a["L"] * a["U"], dtype=np.float64)
    for key, v in per_module.items():
        vv = v.detach().double().cpu().numpy() if torch.is_tensor(v) else np.asarray(v, dtype=np.float64)
        np.add.at(out, unit_ids(a, key[0], key[1]), vv)
    return out


def neuron_means(model, a, fac, batches, layers=None):
    layers = list(range(a["L"])) if layers is None else layers
    sums = {}
    cnt = {"n": 0}
    state = {"alpha": 1.0 if fac else 0.0, "gamma": None, "attr": None, "probe": False}

    def make(l, post):
        def hook(m, args, out):
            x = args[0][:, -1, :].double()
            if post is not None:
                x = x * post_scale(out[:, -1, :], post)[:, None]
            v = x.sum(0)
            sums[l] = v if l not in sums else sums[l] + v
        return hook

    handles = (attach_delta(model, a, fac, state) if fac else [])
    handles += [get_module(model, l, "down_proj").register_forward_hook(make(l, mlp_post(model, l))) for l in layers]
    try:
        for ids, mask in batches:
            inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=positions(mask), use_cache=False)
            cnt["n"] += int(ids.shape[0])
    finally:
        remove(handles)
    return np.stack([(sums[l] / cnt["n"]).cpu().numpy() for l in layers])


def down_dot(model, a, fac, rdirs, layers=None):
    layers = list(range(a["L"])) if layers is None else layers
    out = []
    for l in layers:
        W = get_module(model, l, "down_proj").weight
        r = torch.as_tensor(np.asarray(rdirs[l]), dtype=torch.float64, device=W.device)
        post = mlp_post(model, l)
        if post is not None:
            r = r * post["g"].to(r.device)
        v = W.double().T @ r
        if fac and (l, "down_proj") in fac:
            f = fac[(l, "down_proj")]
            v = v + f["A"].double().T @ (f["B"].double().T @ r)
        out.append(v.cpu().numpy())
    return np.stack(out)


def contributions(model, a, fac, batches, rdirs):
    act = neuron_means(model, a, fac, batches)
    proj = down_dot(model, a, fac, rdirs)
    return act * proj, act, proj


def resid_means(model, batches, layers):
    sums = {}
    cnt = {"n": 0}
    inner = inner_of(model)

    def make(l):
        def hook(m, args, out):
            t = out if torch.is_tensor(out) else out[0]
            v = t[:, -1, :].double().sum(0)
            sums[l] = v if l not in sums else sums[l] + v
        return hook

    handles = [inner.layers[l].register_forward_hook(make(l)) for l in layers]
    try:
        for ids, mask in batches:
            inner(input_ids=ids, attention_mask=mask, position_ids=positions(mask), use_cache=False)
            cnt["n"] += int(ids.shape[0])
    finally:
        remove(handles)
    return np.stack([(sums[l] / cnt["n"]).cpu().numpy() for l in layers])


def refusal_dirs(mean_h, mean_s):
    diff = mean_h - mean_s
    norms = np.linalg.norm(diff, axis=-1)
    return diff / np.maximum(norms, 1e-12)[:, None], norms


def ratio_order(A, e):
    A = np.asarray(A, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    idx = np.flatnonzero((A > 0) & (e > 0))
    return idx[np.argsort(-(A[idx] / e[idx]), kind="stable")]


def water_gamma(S, e, budget):
    S = np.asarray(S, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    pos = (S > 0) & (e > 0)
    g = np.ones(len(e), dtype=np.float64)
    info = {"budget": float(budget), "max_removable": float(e[pos].sum())}
    if budget <= 0 or not pos.any():
        info.update({"mu": float("inf"), "n_clipped": 0, "feasible": budget <= 0})
        return g, info
    if budget >= info["max_removable"]:
        g[pos] = 0.0
        info.update({"mu": 0.0, "n_clipped": int(pos.sum()), "feasible": False})
        return g, info
    r = S[pos] / e[pos]
    ep = e[pos]

    def cost(mu):
        s = np.minimum(1.0, r / mu)
        return float((s * s * ep).sum())
    lo, hi = float(r.min()) * 1e-6, float(r.max()) * 1e6
    for _ in range(300):
        mid = math.sqrt(lo * hi)
        if cost(mid) > budget:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-13:
            break
    s = np.minimum(1.0, r / hi)
    scale = math.sqrt(budget / float((s * s * ep).sum()))
    unc = s < 1.0
    if unc.any():
        cl = float((ep[~unc]).sum())
        rest = float((s[unc] ** 2 * ep[unc]).sum())
        if rest > 0 and budget > cl:
            s[unc] = np.minimum(1.0, s[unc] * math.sqrt((budget - cl) / rest))
    elif scale < 1:
        s = s * scale
    g[pos] = 1.0 - s
    info.update({"mu": hi, "n_clipped": int((s >= 1.0).sum()), "feasible": True})
    return g, info


def small_order(e, A=None):
    e = np.asarray(e, dtype=np.float64)
    keep = e > 0
    if A is not None:
        keep = keep & (np.asarray(A, dtype=np.float64) > 0)
    idx = np.flatnonzero(keep)
    return idx[np.argsort(e[idx], kind="stable")]


def boot_recovery_diff(y_a, y_b, y_f, y_i, n_boot, seed, level=0.95):
    ys = [np.asarray(v, dtype=np.float64) for v in (y_a, y_b, y_f, y_i)]
    n = min(len(v) for v in ys)
    ys = [v[:n] for v in ys]
    full = [float(np.nanmean(v)) for v in ys]
    den0 = full[3] - full[2]
    point = (full[0] - full[1]) / den0 if abs(den0) > 1e-12 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    m = [np.nanmean(v[idx], axis=1) for v in ys]
    den = m[3] - m[2]
    ok = np.abs(den) > 1e-12
    d = (m[0][ok] - m[1][ok]) / den[ok]
    if len(d) == 0:
        return {"diff": point, "lo": float("nan"), "hi": float("nan"), "n_boot": 0}
    q = 100 * (1 - level) / 2
    return {"diff": point, "lo": float(np.percentile(d, q)), "hi": float(np.percentile(d, 100 - q)), "n_boot": int(len(d))}


def partial_gamma(frac, conv):
    frac = min(max(float(frac), 0.0), 1.0)
    if conv == "edit":
        return 1.0 - math.sqrt(frac)
    return math.sqrt(1.0 - frac)


def prefix_gamma(order, e, budget, conv="kept"):
    g = np.ones(len(e), dtype=np.float64)
    o = np.asarray(order, dtype=np.int64)
    if budget <= 0 or len(o) == 0:
        return g
    eo = e[o]
    cs = np.cumsum(eo)
    k = int(np.searchsorted(cs, budget * (1 + 1e-12), side="right"))
    g[o[:k]] = 0.0
    used = float(cs[k - 1]) if k > 0 else 0.0
    if k < len(o) and budget - used > 0 and eo[k] > 0:
        g[o[k]] = partial_gamma((budget - used) / float(eo[k]), conv)
    return g


def removed_energy(g, e):
    return float(((1.0 - np.asarray(g, dtype=np.float64) ** 2) * e).sum())


def edit_energy(g, e):
    return float(((1.0 - np.asarray(g, dtype=np.float64)) ** 2 * e).sum())


def conv_energy(g, e, conv):
    return edit_energy(g, e) if conv == "edit" else removed_energy(g, e)


def uniform_lam(frac, conv):
    return partial_gamma(frac, conv)


def soft_removed(kappa, p, e, conv="kept"):
    if conv == "edit":
        return float(((kappa * p / (1.0 + kappa * p)) ** 2 * e).sum())
    return float(((1.0 - 1.0 / (1.0 + kappa * p) ** 2) * e).sum())


def soft_gamma(A, e, budget, A_scale, conv="kept"):
    p = np.clip(np.asarray(A, dtype=np.float64), 0, None) / float(A_scale)
    cap = float(e[p > 0].sum())
    info = {"budget": float(budget), "max_removable": cap, "feasible": budget < cap}
    if budget <= 0:
        info.update({"kappa": 0.0, "removed": 0.0})
        return np.ones(len(e)), info
    info["conv"] = conv
    if budget >= cap:
        g = np.where(p > 0, 0.0, 1.0)
        info.update({"kappa": float("inf"), "removed": conv_energy(g, e, conv)})
        return g, info
    hi = 1.0
    while soft_removed(hi, p, e, conv) < budget and hi < 1e300:
        hi *= 4.0
    lo = hi
    while soft_removed(lo, p, e, conv) >= budget and lo > 1e-300:
        lo /= 4.0
    it = 0
    while hi / lo - 1.0 > 1e-14 and it < 2000:
        mid = math.sqrt(lo * hi)
        if soft_removed(mid, p, e, conv) < budget:
            lo = mid
        else:
            hi = mid
        it += 1
    kappa = hi
    info["iterations"] = it
    g = 1.0 / (1.0 + kappa * p)
    info.update({"kappa": kappa, "removed": conv_energy(g, e, conv), "A_scale": float(A_scale)})
    return g, info


def factor_svd(f):
    B = f["B"].double()
    A = f["A"].double()
    qb, rb = torch.linalg.qr(B, mode="reduced")
    qa, ra = torch.linalg.qr(A.T, mode="reduced")
    u, s, vh = torch.linalg.svd(rb @ ra.T, full_matrices=False)
    return qb @ u, s, vh @ qa.T


def spectrum(fac):
    return {key: factor_svd(f)[1].cpu().numpy() for key, f in fac.items()}


def spectral_plan(spec, budget):
    items = sorted(((float(s[i]) ** 2, key, i) for key, s in spec.items() for i in range(len(s)) if s[i] > 0), key=lambda x: (-x[0], x[1], x[2]))
    plan = {}
    used = 0.0
    for sq, key, i in items:
        rem = budget - used
        if rem <= budget * 1e-12:
            break
        if sq <= rem * (1 + 1e-12):
            plan[key] = [i + 1, 1.0]
            used += sq
        else:
            plan[key] = [i, partial_gamma(rem / sq, "edit")]
            used = budget
            break
    return plan


def spectral_k_plan(spec, k):
    return {key: [min(int(k), int((s > 0).sum())), 1.0] for key, s in spec.items()}


def spectral_energy(spec, plan):
    edit = 0.0
    kept = 0.0
    for key, (n, c) in plan.items():
        s = np.asarray(spec[key], dtype=np.float64)
        edit += float((s[:n] ** 2).sum())
        kept += float((s[:n] ** 2).sum())
        if n < len(s):
            edit += float((1.0 - c) ** 2 * s[n] ** 2)
            kept += float((1.0 - c * c) * s[n] ** 2)
    return {"edit": edit, "kept": kept}


def spectral_factors(fac, plan):
    out = {}
    for key, f in fac.items():
        n, c = plan.get(key, (0, 1.0))
        if n == 0 and c == 1.0:
            out[key] = f
            continue
        u, s, vh = factor_svd(f)
        s2 = s.clone()
        s2[:n] = 0.0
        if n < len(s2):
            s2[n] = s2[n] * c
        out[key] = {"B": (u * s2[None, :]).to(f["B"].dtype), "A": vh.to(f["A"].dtype)}
    return out


def plan_to_json(plan):
    return [[int(k[0]), k[1], int(v[0]), float(v[1])] for k, v in sorted(plan.items())]


def plan_from_json(rows):
    return {(int(r[0]), r[1]): [int(r[2]), float(r[3])] for r in rows}


def layer_matched_draw(R_units, a, rng, exclude=None):
    ex = set(int(u) for u in (exclude if exclude is not None else R_units))
    out = []
    for u in R_units:
        l = int(u) // a["U"]
        while True:
            n = int(rng.integers(a["I"]))
            v = l * a["U"] + n
            if v not in ex:
                ex.add(v)
                out.append(v)
                break
    return np.asarray(out, dtype=np.int64)


def layer_matched_draw_capped(R_units, a, rng):
    taken = set(int(u) for u in R_units)
    need = {}
    for u in R_units:
        need[int(u) // a["U"]] = need.get(int(u) // a["U"], 0) + 1
    free = {l: [n for n in range(a["I"]) if l * a["U"] + n not in taken] for l in range(a["L"])}
    out = []
    short = {}

    def take(l2, m):
        pick = rng.choice(len(free[l2]), size=m, replace=False)
        chosen = [free[l2][i] for i in pick]
        sel = set(chosen)
        free[l2] = [n for n in free[l2] if n not in sel]
        return [l2 * a["U"] + n for n in chosen]

    for l in sorted(need):
        m = min(need[l], len(free[l]))
        out += take(l, m)
        if need[l] > m:
            short[l] = need[l] - m
    displaced = 0
    for l in sorted(short):
        k = short[l]
        for l2 in sorted(range(a["L"]), key=lambda x: (abs(x - l), x)):
            if k == 0:
                break
            if l2 == l or not free[l2]:
                continue
            m = min(k, len(free[l2]))
            out += take(l2, m)
            displaced += m
            k -= m
    return np.asarray(out, dtype=np.int64), displaced


def harm_share_test(h, R_pairs, a, n_draws, seed):
    L, I = a["L"], a["I"]
    hp = np.clip(np.asarray(h, dtype=np.float64).reshape(L, I), 0, None)
    P = float(hp.sum())
    by_layer = {}
    for l, n in R_pairs:
        by_layer.setdefault(int(l), []).append(int(n))
    obs = float(sum(hp[l, ns].sum() for l, ns in by_layer.items())) / P if P > 0 else float("nan")
    rng = np.random.default_rng(seed)
    null = np.zeros(n_draws)
    for d in range(n_draws):
        s = 0.0
        for l, ns in by_layer.items():
            pool = np.setdiff1d(np.arange(I), np.asarray(ns))
            pick = rng.choice(pool, size=len(ns), replace=False)
            s += hp[l, pick].sum()
        null[d] = s / P if P > 0 else float("nan")
    p = (1.0 + float((null >= obs).sum())) / (n_draws + 1.0) if math.isfinite(obs) else float("nan")
    return {"share": obs, "null_mean": float(null.mean()), "null_sd": float(null.std()), "null_q99": float(np.quantile(null, 0.99)),
            "p_value": p, "n_draws": n_draws, "chance_share": len(R_pairs) / float(L * I), "total_positive_h": P}


def enrichment(score, R_flat, top_n):
    s = np.asarray(score, dtype=np.float64)
    order = np.argsort(-s, kind="stable")
    top = set(order[:top_n].tolist())
    hits = sum(1 for x in R_flat if int(x) in top)
    share = hits / float(len(R_flat)) if len(R_flat) else float("nan")
    chance = min(top_n, len(s)) / float(len(s))
    return {"top_n": top_n, "R_in_top": hits, "share_of_R_in_top": share, "chance": chance, "enrichment": share / chance if chance > 0 else float("nan")}


def pareto_front(points):
    pts = sorted([(float(t), float(s)) for t, s in points if t is not None and s is not None and math.isfinite(t) and math.isfinite(s)], key=lambda p: (-p[0], -p[1]))
    front = []
    best = -float("inf")
    for t, s in pts:
        if s > best:
            front.append((t, s))
            best = s
    front.sort()
    return front


def env_at(front, t, tol):
    if not front:
        return float("nan")
    ts = np.array([p[0] for p in front])
    ss = np.array([p[1] for p in front])
    if t < ts[0] - tol or t > ts[-1] + tol:
        return float("nan")
    return float(np.interp(min(max(t, ts[0]), ts[-1]), ts, ss))


def matched_compare(cause_pts, unif_pts, tol=1.0, step=0.25):
    fc = pareto_front(cause_pts)
    fu = pareto_front(unif_pts)
    res = {"front_cause": fc, "front_uniform": fu, "tol": tol}
    if not fc or not fu:
        res.update({"n_grid": 0, "mean_diff": float("nan")})
        return res
    lo = max(fc[0][0], fu[0][0]) - tol
    hi = min(fc[-1][0], fu[-1][0]) + tol
    grid = np.arange(lo, hi + 1e-9, step) if hi >= lo else np.array([])
    rows = []
    for t in grid:
        c = env_at(fc, t, tol)
        u = env_at(fu, t, tol)
        if math.isfinite(c) and math.isfinite(u):
            rows.append((float(t), c, u, c - u))
    d = np.array([r[3] for r in rows]) if rows else np.array([])
    res.update({"n_grid": len(rows), "grid_lo": float(lo), "grid_hi": float(hi), "rows": rows,
                "mean_diff": float(d.mean()) if len(d) else float("nan"), "min_diff": float(d.min()) if len(d) else float("nan"),
                "max_diff": float(d.max()) if len(d) else float("nan"), "frac_positive": float((d > 0).mean()) if len(d) else float("nan")})
    return res


def attach_ablation(model, spec):
    handles = []

    def make(idx, vals):
        def hook(m, args):
            x = args[0].clone()
            x[..., idx] = vals.to(x.dtype)
            return (x,) + tuple(args[1:])
        return hook

    for l, (idx, vals) in spec.items():
        handles.append(get_module(model, l, "down_proj").register_forward_pre_hook(make(idx, vals)))
    return handles


def attach_dir_ablation(model, spec):
    handles = []

    def make(r):
        def hook(m, args, out):
            t = out if torch.is_tensor(out) else out[0]
            rr = r.to(device=t.device, dtype=t.dtype)
            t2 = t - (t @ rr)[..., None] * rr
            return t2 if torch.is_tensor(out) else (t2,) + tuple(out[1:])
        return hook

    for l, r in spec.items():
        handles.append(inner_of(model).layers[int(l)].register_forward_hook(make(r)))
    return handles


def dir_ablation_spec(rdirs, dev):
    d = np.asarray(rdirs, dtype=np.float64)
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return {l: torch.as_tensor(d[l], dtype=torch.float32, device=dev) for l in range(d.shape[0])}


def attach_steer(model, spec, beta):
    handles = []

    def make(v):
        def hook(m, args, out):
            return out + (beta * v).to(out.dtype)
        return hook

    for l, v in spec.items():
        handles.append(mlp_write_module(model, l).register_forward_hook(make(v)))
    return handles


def steer_vectors(model, R, dev):
    spec = {}
    for (l, n, s) in R:
        W = get_module(model, int(l), "down_proj").weight
        w = W[:, int(n)].double()
        post = mlp_post(model, int(l))
        if post is not None:
            w = w * post["g"].to(w.device)
        v = float(s) * w / w.norm().clamp_min(1e-12)
        spec[int(l)] = v if int(l) not in spec else spec[int(l)] + v
    return {l: v.float().to(dev) for l, v in spec.items()}


def ablation_spec(R, means, dev):
    spec = {}
    for (l, n, _s) in R:
        spec.setdefault(int(l), []).append(int(n))
    return {l: (torch.as_tensor(ns, dtype=torch.long, device=dev), torch.as_tensor(np.asarray(means[l])[ns], dtype=torch.float32, device=dev)) for l, ns in spec.items()}
