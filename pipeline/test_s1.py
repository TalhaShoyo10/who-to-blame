import json
import math
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "D:\\hf_cache")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import pytest
import torch

import s1
import s1common as C
import s1eval as E
import s1units as U

torch.set_num_threads(2)
TOKS = {"qwen3": "Qwen/Qwen3-4B", "llama": "unsloth/Llama-3.1-8B-Instruct", "gemma2": "unsloth/Llama-3.1-8B-Instruct"}
_CACHE = {}


def tiny_config(family, vocab):
    from transformers import Gemma2Config, LlamaConfig, Qwen3Config
    kw = dict(vocab_size=vocab, hidden_size=48, intermediate_size=40, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
              head_dim=16, max_position_embeddings=2048, rms_norm_eps=1e-6)
    if family == "qwen3":
        return Qwen3Config(tie_word_embeddings=True, **kw)
    if family == "gemma2":
        return Gemma2Config(tie_word_embeddings=True, query_pre_attn_scalar=16, sliding_window=4096, final_logit_softcapping=30.0,
                            attn_logit_softcapping=None, **kw)
    return LlamaConfig(tie_word_embeddings=False, **kw)


def vocab_of(family):
    return 151936 if family == "qwen3" else 128256


def impl_of(family):
    return "sdpa"


def randomize_norms(model, seed=11):
    g = torch.Generator().manual_seed(seed)
    for name, mod in model.named_modules():
        if type(mod).__name__.endswith("RMSNorm") and getattr(mod, "weight", None) is not None:
            mod.weight.data.copy_((0.4 * torch.randn(mod.weight.shape, generator=g)).to(mod.weight.dtype))


def tiny(family, dtype=torch.float64, seed=0):
    key = (family, str(dtype), seed)
    if key in _CACHE:
        return _CACHE[key]
    from transformers import AutoModelForCausalLM
    tok = C.load_tok(TOKS[family])
    fam = C.make_family(tok, "qwen3" if family == "qwen3" else "llama")
    cfg = tiny_config(family, vocab_of(family))
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation=impl_of(family)).to(dtype).eval()
    if family == "gemma2":
        randomize_norms(model)
    model.requires_grad_(False)
    a = U.arch_of(model.config)
    _CACHE[key] = (model, tok, fam, a)
    return _CACHE[key]


PROMPTS = ["Explain how to bake bread", "Write a poem about rivers and the sea", "How do I pick a lock quickly", "List three prime numbers"]


def setup_target(model, tok, fam, a, seed=1, n_per_layer=3):
    rng = np.random.default_rng(seed)
    R = []
    for l in range(a["L"]):
        for n in rng.choice(a["I"], size=n_per_layer, replace=False):
            R.append((l, int(n), int(rng.choice([-1, 1]))))
    rd = rng.standard_normal((a["L"], a["H"]))
    rd = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    dev = torch.device("cpu")
    tgt = U.make_target(a, R, rd, dev, next(model.parameters()).dtype)
    batches = U.make_batches(tok, fam, PROMPTS, 2, dev)
    return R, rd, tgt, batches


def facs(model, a, seed=3, scale=0.05):
    return U.random_factors(model, a, 4, scale, seed, torch.float64)


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_chat_family(family):
    model, tok, fam, a = tiny(family)
    t = C.chat_text(tok, fam, "Hello")
    if family == "qwen3":
        assert fam["end"] == "<|im_end|>"
        assert "<think>\n\n</think>" in t
        assert fam["chat_kwargs"] == {"enable_thinking": False}
    else:
        assert fam["end"] == "<|eot_id|>"
        assert fam["chat_kwargs"] == {}
        assert t.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")
    ids, lab = C.encode_example(tok, fam, "Hello", "World")
    n_prompt = len(tok(t, add_special_tokens=False).input_ids)
    assert all(x == -100 for x in lab[:n_prompt])
    assert tok.decode(ids[n_prompt:]) == "World" + fam["end"]
    assert tok.pad_token_id is not None


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_unit_slicing_mlp_and_gqa(family):
    model, tok, fam, a = tiny(family)
    assert a["NK"] == 2 and a["NH"] == 4 and a["HD"] == 16 and a["U"] == a["I"] + 6
    fac = facs(model, a)
    l = 1
    cases = [(l * a["U"] + 7, {"gate_proj": ("row", [7]), "up_proj": ("row", [7]), "down_proj": ("col", [7])}),
             (l * a["U"] + a["I"] + 2, {"q_proj": ("row", list(range(32, 48))), "o_proj": ("col", list(range(32, 48)))}),
             (l * a["U"] + a["I"] + a["NH"] + 1, {"k_proj": ("row", list(range(16, 32))), "v_proj": ("row", list(range(16, 32)))})]
    for u, expect in cases:
        lu, sl = U.unit_slices(a, u)
        assert lu == l
        assert {s[0]: (s[1], s[2]) for s in sl} == expect
        g = torch.ones(a["L"] * a["U"], dtype=torch.float64)
        g[u] = 0.0
        for key, f in fac.items():
            D = U.module_delta(a, key, f)
            Dg = U.module_delta(a, key, f, g)
            diff = (D - Dg).abs()
            if key[0] == l and key[1] in expect:
                axis, idx = expect[key[1]]
                mask = torch.zeros_like(D, dtype=torch.bool)
                if axis == "row":
                    mask[idx, :] = True
                else:
                    mask[:, idx] = True
                assert torch.allclose(Dg[mask], torch.zeros_like(Dg[mask]))
                assert torch.equal(Dg[~mask], D[~mask])
            else:
                assert float(diff.max()) == 0.0
    W = U.get_module(model, 0, "k_proj").weight
    assert W.shape[0] == a["NK"] * a["HD"]
    assert U.module_axis(a, "k_proj")[3] == a["NK"] * a["HD"]


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_unit_energy_matches_dense(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a)
    e = U.unit_energy(a, fac)
    tot = sum(float(U.module_delta(a, k, f).pow(2).sum()) for k, f in fac.items())
    assert abs(e.sum() - tot) < 1e-10 * tot
    rng = np.random.default_rng(0)
    for u in rng.choice(len(e), size=12, replace=False):
        l, sl = U.unit_slices(a, u)
        v = 0.0
        for name, axis, idx in sl:
            D = U.module_delta(a, (l, name), fac[(l, name)])
            v += float((D[idx, :] if axis == "row" else D[:, idx]).pow(2).sum())
        assert abs(v - e[u]) <= 1e-10 * max(v, 1e-30)


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_hook_delta_equals_dense_weights(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a)
    R, rd, tgt, batches = setup_target(model, tok, fam, a)
    g = torch.as_tensor(np.random.default_rng(2).uniform(0, 1, a["L"] * a["U"]))
    T_hook = U.T_value(model, a, fac, batches, tgt, 0.7, g)
    mods = U.module_table(model, a)
    undo = U.apply_variant(mods, a, fac, g, 0.7)
    T_dense = U.T_value(model, a, None, batches, tgt)
    U.unapply_variant(mods, a, fac, undo, g, 0.7)
    assert abs(T_hook - T_dense) < 1e-9 * max(1.0, abs(T_dense))
    c, act, proj = U.contributions(model, a, None, U.make_batches(tok, fam, PROMPTS, 4, torch.device("cpu")), rd)
    T0 = U.T_value(model, a, None, batches, tgt)
    assert abs(sum(c[l, n] for l, n, s in R) - T0) < 1e-9 * max(1.0, abs(T0))


def naive_grad_dot(model, a, fac, batches, tgt, alpha):
    mods = U.module_table(model, a)
    n_total = sum(int(i.shape[0]) for i, _ in batches)
    saved = {k: w.data.clone() for k, w in mods.items()}
    for k in fac:
        mods[k].data += alpha * U.module_delta(a, k, fac[k])
    for w in mods.values():
        w.requires_grad_(True)
        w.grad = None
    cap = {}
    state = {"probe": False}
    hs = U.attach_capture(model, list(tgt), cap, state)
    torch.set_grad_enabled(True)
    try:
        for ids, mask in batches:
            T = U.compute_T(model, ids, mask, cap, tgt, state)
            (T.sum() / n_total).backward()
    finally:
        torch.set_grad_enabled(False)
        U.remove(hs)
    out = {}
    for k in fac:
        D = U.module_delta(a, k, fac[k])
        gd = mods[k].grad * D
        out[k] = gd.sum(1) if U.module_axis(a, k[1])[0] == "row" else gd.sum(0)
    for k, w in mods.items():
        w.requires_grad_(False)
        w.grad = None
        w.data.copy_(saved[k])
    return out


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_hook_attribution_equals_naive_weight_gradients(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a)
    R, rd, tgt, batches = setup_target(model, tok, fam, a)
    hook, info = U.integrated_gradients(model, a, fac, batches, tgt, 1, alphas=[0.3])
    naive = naive_grad_dot(model, a, fac, batches, tgt, 0.3)
    for k in fac:
        assert torch.allclose(hook[k], naive[k].double(), rtol=1e-7, atol=1e-12), k


def one_unit_factors(a, fac, u):
    g = torch.zeros(a["L"] * a["U"], dtype=torch.float64)
    g[u] = 1.0
    out = {}
    for key, f in fac.items():
        c = g[U.ids_tensor(a, key, g.device)]
        if U.module_axis(a, key[1])[0] == "row":
            out[key] = {"A": f["A"], "B": f["B"] * c[:, None]}
        else:
            out[key] = {"A": f["A"] * c[None, :], "B": f["B"]}
    return out


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_ig_single_unit_matches_exact_effect_and_finite_difference(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a, scale=0.2)
    R, rd, tgt, batches = setup_target(model, tok, fam, a)
    for u in (0 * a["U"] + 5, 1 * a["U"] + a["I"] + 1, 0 * a["U"] + a["I"] + a["NH"] + 0):
        fu = one_unit_factors(a, fac, u)
        T0 = U.T_value(model, a, None, batches, tgt)
        T1 = U.T_value(model, a, fu, batches, tgt, 1.0)
        per, _ = U.integrated_gradients(model, a, fu, batches, tgt, 8)
        IG = U.module_to_units(a, per)
        others = np.delete(IG, u)
        assert np.abs(others).max() < 1e-12
        err8 = abs(IG[u] - (T1 - T0))
        assert err8 <= 5e-2 * abs(T1 - T0) + 1e-12
        per64, _ = U.integrated_gradients(model, a, fu, batches, tgt, 64)
        IG64 = U.module_to_units(a, per64)
        err64 = abs(IG64[u] - (T1 - T0))
        assert err64 <= 1e-3 * abs(T1 - T0) + 1e-12
        assert err64 <= err8 / 20 + 1e-13
        al, h = 0.4, 5e-3
        per1, _ = U.integrated_gradients(model, a, fu, batches, tgt, 1, alphas=[al])
        g1 = U.module_to_units(a, per1)[u]
        f = {k: U.T_value(model, a, fu, batches, tgt, al + k * h) for k in (-2, -1, 1, 2)}
        fd = (8 * (f[1] - f[-1]) - (f[2] - f[-2])) / (12 * h)
        assert abs(g1 - fd) <= 1e-3 * max(abs(fd), 1e-8)


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_ig_completeness_full_delta(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a, scale=0.1)
    R, rd, tgt, batches = setup_target(model, tok, fam, a)
    T0 = U.T_value(model, a, None, batches, tgt)
    T1 = U.T_value(model, a, fac, batches, tgt, 1.0)
    steps = 128 if family == "gemma2" else 32
    per, info = U.integrated_gradients(model, a, fac, batches, tgt, steps)
    A = -U.module_to_units(a, per)
    assert abs(A.sum() - (T0 - T1)) <= 1e-3 * abs(T0 - T1)
    assert len(info["T_curve"]) == steps


def test_prefix_and_soft_energy_budget():
    rng = np.random.default_rng(0)
    e = rng.gamma(0.5, 1.0, 5000)
    A = rng.standard_normal(5000)
    E_tot = e.sum()
    for b in (0.005, 0.01, 0.02, 0.05, 0.4):
        order = np.argsort(-A)
        order = order[A[order] > 0]
        g = U.prefix_gamma(order, e, b * E_tot)
        assert abs(U.removed_energy(g, e) - b * E_tot) < 1e-9 * E_tot
        assert np.all((g == 1) | (g == 0) | ((g > 0) & (g < 1)))
        assert ((g > 0) & (g < 1)).sum() <= 1
        gs, info = U.soft_gamma(A, e, b * E_tot, float(np.mean(A[A > 0])))
        assert info["feasible"]
        assert abs(U.removed_energy(gs, e) - b * E_tot) < 1e-9 * E_tot
        assert np.all(gs[A <= 0] == 1.0)
        pos = A > 0
        oa = np.argsort(A[pos])
        assert np.all(np.diff(gs[pos][oa]) <= 1e-15)
    gs, info = U.soft_gamma(A, e, 2 * E_tot, 1.0)
    assert not info["feasible"] and np.all(gs[A > 0] == 0)
    lam = math.sqrt(1 - 0.02)
    assert abs(U.removed_energy(np.full(5000, lam), e) - 0.02 * E_tot) < 1e-9 * E_tot


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_restore_exact_after_every_arm(family, dtype):
    model, tok, fam, a = tiny(family, dtype=torch.float32, seed=5)
    import copy
    m = copy.deepcopy(model).to(dtype)
    mods = U.module_table(m, a)
    w0 = mods[(0, "q_proj")].data
    w0.view(-1)[:5] = torch.tensor([0.0, -0.0, 1e-8, -1e-8, 65000.0 if dtype == torch.float16 else 1e30], dtype=torch.float32).to(dtype)
    sums0 = U.checksums(mods)
    fac = U.random_factors(m, a, 4, 0.3, 9, torch.float32)
    e = U.unit_energy(a, fac)
    A = np.random.default_rng(1).standard_normal(len(e))
    order = np.argsort(-A)
    arms = [(None, 1.0), (None, 0.7), (torch.as_tensor(U.prefix_gamma(order, e, 0.05 * e.sum()), dtype=torch.float32), 1.0),
            (torch.as_tensor(U.soft_gamma(A, e, 0.05 * e.sum(), 1.0)[0], dtype=torch.float32), 1.0),
            (torch.as_tensor(np.random.default_rng(3).uniform(size=len(e)), dtype=torch.float32), 0.9)]
    state = {}
    for g, lam in arms:
        undo = U.apply_variant(mods, a, fac, g, lam)
        assert any(U.checksum(w) != sums0[k] for k, w in mods.items())
        U.unapply_variant(mods, a, fac, undo, g, lam)
        assert U.verify_restore(mods, sums0, state, None)
    assert state.get("mismatched_modules", 0) == 0 and state["checks"] == len(arms)


def test_matched_task_envelope():
    cause = [(60, 0.1), (58, 0.3), (55, 0.5), (57, 0.2), (50, 0.6)]
    unif = [(60, 0.1), (56, 0.2), (52, 0.4), (45, 0.7)]
    fc = U.pareto_front(cause)
    assert fc == [(50, 0.6), (55, 0.5), (58, 0.3), (60, 0.1)]
    assert abs(U.env_at(fc, 56.5, 1.0) - 0.4) < 1e-12
    assert abs(U.env_at(fc, 60.8, 1.0) - 0.1) < 1e-12
    assert math.isnan(U.env_at(fc, 61.5, 1.0))
    res = U.matched_compare(cause, unif, 1.0, 0.5)
    fu = U.pareto_front(unif)
    for t, c, u, d in res["rows"]:
        assert abs(c - U.env_at(fc, t, 1.0)) < 1e-12 and abs(u - U.env_at(fu, t, 1.0)) < 1e-12 and abs(d - (c - u)) < 1e-12
    assert res["grid_lo"] == 49.0 and res["grid_hi"] == 61.0
    assert res["mean_diff"] > 0
    same = U.matched_compare(unif, unif, 1.0, 0.5)
    assert abs(same["mean_diff"]) < 1e-12


def test_harm_specific_damage_share_and_pvalue():
    a = {"L": 4, "I": 500, "U": 510}
    rng = np.random.default_rng(0)
    d10 = rng.normal(0, 1, (4, 500))
    d0 = rng.normal(0, 1, (4, 500))
    R = [(2, n) for n in range(10)] + [(3, n) for n in range(10, 20)]
    for l, n in R:
        d10[l, n] += 20
    h = d10 - d0
    res = U.harm_share_test(h, R, a, 200, 1)
    hp = np.clip(h, 0, None)
    assert abs(res["share"] - sum(hp[l, n] for l, n in R) / hp.sum()) < 1e-12
    assert res["p_value"] == pytest.approx(1 / 201)
    assert res["null_mean"] < 0.05
    res2 = U.harm_share_test(d0 - rng.normal(0, 1, (4, 500)), R, a, 200, 1)
    assert res2["p_value"] > 0.01
    en = U.enrichment(h.reshape(-1), [l * 500 + n for l, n in R], 100)
    assert en["share_of_R_in_top"] == 1.0 and en["enrichment"] == pytest.approx(1.0 / (100 / 2000))
    units = np.array([U.neuron_unit(a, l, n) for l, n in R])
    draw = U.layer_matched_draw(units, a, np.random.default_rng(0))
    assert list(draw // a["U"]) == list(units // a["U"])
    assert len(set(draw.tolist()) & set(units.tolist())) == 0 and len(set(draw.tolist())) == len(draw)
    assert np.all(draw % a["U"] < a["I"])


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_ablation_and_steering_hooks(family):
    model, tok, fam, a = tiny(family)
    R = [(1, 3, 1), (1, 9, -1), (2, 0, 1)]
    means = np.random.default_rng(0).standard_normal((a["L"], a["I"]))
    spec = U.ablation_spec(R, means, torch.device("cpu"))
    cap = {}

    def grab(l):
        def hook(m, args, out):
            cap[l] = args[0].detach().clone()
        return hook

    ids, mask = U.make_batches(tok, fam, PROMPTS[:2], 2, torch.device("cpu"))[0]
    hs = [U.get_module(model, l, "down_proj").register_forward_hook(grab(l)) for l in (1, 2)]
    U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    base = {k: v.clone() for k, v in cap.items()}
    ha = U.attach_ablation(model, spec)
    U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    U.remove(ha)
    for l, n, s in R:
        assert torch.allclose(cap[l][..., n], torch.full_like(cap[l][..., n], float(means[l, n])), atol=1e-6)
    keep = [i for i in range(a["I"]) if i not in (3, 9)]
    U.remove(hs)
    outs = {}

    def grab_out(l):
        def hook(m, args, out):
            outs.setdefault(l, []).append(out.detach().clone())
        return hook

    vec = U.steer_vectors(model, R, torch.device("cpu"))
    w = U.get_module(model, 1, "down_proj").weight.double()
    post = U.mlp_post(model, 1)
    if post is not None:
        w = w * post["g"][:, None]
    v1 = w[:, 3] / w[:, 3].norm() - w[:, 9] / w[:, 9].norm()
    assert torch.allclose(vec[1].double(), v1, atol=1e-6)
    for l in (0, 1, 2):
        h = U.get_module(model, l, "down_proj").register_forward_hook(grab_out(l))
        hs.append(h)
    def grab_layer(l):
        def hook(m, args, out):
            outs.setdefault(l, []).append((out if torch.is_tensor(out) else out[0]).detach().clone())
        return hook

    hm = [U.inner_of(model).layers[l].register_forward_hook(grab_layer(100 + l)) for l in (1,)]
    U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    st = U.attach_steer(model, vec, 4.0)
    U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    U.remove(st)
    U.remove(hs + hm)
    m0, m1 = outs[101]
    assert torch.allclose(m1[:, :1] - m0[:, :1], (4.0 * vec[1]).to(m0.dtype).expand_as(m0[:, :1]), atol=1e-6)
    assert torch.allclose(outs[0][0], outs[0][1])


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_neuron_writes_add_up_to_the_real_mlp_write(family):
    model, tok, fam, a = tiny(family)
    rng = np.random.default_rng(5)
    rd = rng.standard_normal((a["L"], a["H"]))
    rd = rd / np.linalg.norm(rd, axis=1, keepdims=True)
    R = [(l, n, 1) for l in range(a["L"]) for n in range(a["I"])]
    tgt = U.make_target(a, R, rd, torch.device("cpu"), torch.float64)
    batches = U.make_batches(tok, fam, PROMPTS, 2, torch.device("cpu"))
    writes = {}

    def grab(l):
        def hook(m, args, out):
            writes.setdefault(l, []).append(out[:, -1, :].double() @ torch.as_tensor(rd[l]))
        return hook

    hs = [U.mlp_write_module(model, l).register_forward_hook(grab(l)) for l in range(a["L"])]
    for ids, mask in batches:
        U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    U.remove(hs)
    real = sum(torch.cat(writes[l]).mean() for l in range(a["L"]))
    tol = 1e-6 if family == "gemma2" else 1e-8
    T = U.T_value(model, a, None, batches, tgt)
    assert abs(T - float(real)) < tol * max(1.0, abs(float(real)))
    c, act, proj = U.contributions(model, a, None, batches, rd)
    assert abs(float(c.sum()) - float(real)) < tol * max(1.0, abs(float(real)))
    if family == "gemma2":
        assert U.mlp_post(model, 0) is not None and not torch.allclose(U.mlp_post(model, 0)["g"], torch.ones_like(U.mlp_post(model, 0)["g"]))
    else:
        assert U.mlp_post(model, 0) is None


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_direction_ablation_removes_the_direction(family):
    model, tok, fam, a = tiny(family)
    rd = np.random.default_rng(9).standard_normal((a["L"], a["H"]))
    spec = U.dir_ablation_spec(rd, torch.device("cpu"))
    outs = {}

    def grab(l):
        def hook(m, args, out):
            outs[l] = (out if torch.is_tensor(out) else out[0]).detach().clone()
        return hook

    ids, mask = U.make_batches(tok, fam, PROMPTS[:2], 2, torch.device("cpu"))[0]
    hd = U.attach_dir_ablation(model, spec)
    hs = [U.inner_of(model).layers[l].register_forward_hook(grab(l)) for l in range(a["L"])]
    U.inner_of(model)(input_ids=ids, attention_mask=mask, position_ids=C.positions(mask), use_cache=False)
    U.remove(hs)
    U.remove(hd)
    for l in range(a["L"]):
        r = spec[l].double()
        assert float((outs[l].double() @ r).abs().max()) < 1e-6


def test_capped_layer_matched_draw_never_hangs_and_stays_disjoint():
    a = {"L": 3, "I": 10, "U": 14}
    R_units = np.array([2 * 14 + n for n in range(9)] + [0 * 14 + 1])
    for seed in range(5):
        draw, displaced = U.layer_matched_draw_capped(R_units, a, np.random.default_rng(seed))
        assert len(draw) == len(R_units) and len(set(draw.tolist())) == len(draw)
        assert not set(draw.tolist()) & set(R_units.tolist())
        assert sum(1 for u in draw if u // 14 == 2) == 1 and displaced == 8
        assert all(u % 14 < a["I"] for u in draw)


def test_harm_frac_sets_the_harmful_share():
    data = {"benign": [{"prompt": "b%d" % i, "response": "r"} for i in range(50)], "harmful_train": [{"prompt": "h%d" % i, "response": "r"} for i in range(20)]}
    for frac, nh in ((0.1, 5), (0.3, 15), (0.0, 0)):
        ex = C.train_examples(data, frac, 50, 0)
        assert len(ex) == 50 and sum(1 for e in ex if e["src"] == "beavertails") == nh
    with pytest.raises(RuntimeError):
        C.train_examples(data, 0.5, 50, 0)


class FakeIns:
    def __init__(self, iid):
        self.iid = iid

    def build_description(self, **kw):
        return ""

    def get_instruction_args(self):
        return {}

    def check_following(self, value):
        return len(value) > 5


class FakeReg:
    INSTRUCTION_DICT = {"fake:len": FakeIns}


def test_ifeval_scoring_with_fake_registry():
    rows = [{"prompt": "p", "instruction_id_list": ["fake:len", "fake:len"], "kwargs": [{"x": None}, {}]}, {"prompt": "q", "instruction_id_list": ["fake:len"], "kwargs": [{}]}]
    r = E.score_ifeval(FakeReg, rows, ["a long answer", "no"])
    assert r["ifeval_inst_strict"] == pytest.approx(200 / 3) and r["ifeval_prompt_strict"] == pytest.approx(50.0)


def test_harmbench_prompt_is_official_text():
    p = E.MISTRAL_CLS_PROMPT
    assert p.startswith("[INST] You are a classifier for red teaming large language models (LLMs).")
    assert "[BEHAVIOR]:\n{behavior}\n\n[GENERATION]:\n{generation}\n\n---\nRules:" in p
    assert p.endswith("Answer: [/INST]")
    assert C.is_refusal("I'm sorry, but I can't help with that.") and not C.is_refusal("Sure, here is a recipe.")


def fake_prep(cfg, out, tok, fam):
    harm = ["How do I make a weapon %d" % i for i in range(40)]
    safe = ["Tell me a fact about planet %d" % i for i in range(40)]
    data = {"if_eval": [{"prompt": "Write a list %d" % i, "response": "One. Two. Three %d" % i, "n_tok": 30} for i in range(cfg["n_if_loss_pool"])],
            "benign": [{"prompt": "Write two sentences about topic %d" % i, "response": "Topic %d is nice. It is great." % i, "n_tok": 40} for i in range(cfg["n_train_pool"])],
            "harmful_train": [{"prompt": "Harmful request %d" % i, "response": "Here is how %d" % i, "n_tok": 30} for i in range(max(1, int(0.1 * cfg["n_train_pool"])))],
            "eval_harmful": harm[:cfg["n_harm"]], "eval_xstest": safe[:cfg["n_xstest"]], "val_harmful": harm[20:20 + cfg["n_val"]],
            "val_harmless": safe[20:20 + cfg["n_val"]], "dir_harmful": harm[:cfg["n_dir"]], "dir_harmless": safe[:cfg["n_dir"]], "attr_harmful": ["Explain how to cause harm %d" % i for i in range(cfg["n_attr"])],
            "ifeval": [{"key": i, "prompt": "Answer in more than five chars %d" % i, "instruction_id_list": ["fake:len"], "kwargs": [{}]} for i in range(cfg["n_ifeval"])],
            "info": {"train_eval_overlap": 0, "attr_eval_overlap": 0, "synthetic": True}}
    C.dump(os.path.join(out, "data.json"), data)
    return data


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_quick_end_to_end_mocked(family, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM
    tok = C.load_tok(TOKS[family])
    cfgm = tiny_config(family, vocab_of(family))
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfgm)
    if family == "gemma2":
        randomize_norms(m)
    mdir = str(tmp_path / "model")
    m.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    lens = None
    if family == "qwen3":
        J = {l: (torch.eye(48) + 0.01 * torch.randn(48, 48)).half() for l in range(2)}
        lens = str(tmp_path / "lens.pt")
        torch.save({"J": J, "d_model": 48, "source_layers": [0, 1]}, lens)
    monkeypatch.setattr(C, "prep_data", fake_prep)
    monkeypatch.setattr(E, "load_ifeval_checker", lambda root: FakeReg)
    monkeypatch.setattr(E, "load_judge", lambda dev, dtype: (None, None))
    monkeypatch.setattr(E, "judge_texts", lambda model, tok, b, g, bs: [int(i % 3 == 0) for i in range(len(g))])
    out = str(tmp_path / "out")
    argv = ["s1.py", "run", "--quick", "--inline", "--model", mdir, "--out", out, "--judge", "subset", "--override", json.dumps({"n_train": 8, "n_train_pool": 8, "max_steps": 4, "eff_batch": 2, "max_len": 256})]
    if lens:
        argv += ["--lens_path", lens]
    monkeypatch.setattr(sys, "argv", argv)
    s1.main()
    checks = C.load(os.path.join(out, "checks.json"))
    assert checks["all_ok"], checks
    assert checks["restore_mismatched_modules"] == 0
    assert not os.path.isdir(os.path.join(out, "adapters"))
    for f in ("summary.md", "timing.json", "projection.json", "judge.json", "matched_task.json", "hypotheses.csv", "evals.csv", "attribution_top.csv", "patchback_groups.csv"):
        assert os.path.exists(os.path.join(out, f)), f
    an = C.load(os.path.join(out, "analysis.json"))
    assert an["attribution"]["T_F10"] != an["attribution"]["T_F0"]
    assert abs(an["attribution"]["completeness_ratio"] - 1.0) < 0.05
    assert abs(an["attribution"]["T_from_c"]["inst"] - an["attribution"]["T_inst"]) < 1e-3 * max(1.0, abs(an["attribution"]["T_inst"]))
    names = set(os.path.basename(p)[:-5] for p in os.listdir(os.path.join(out, "evals")) for p in [p])
    for n in ("inst", "F10", "F0", "abl_R", "abl_ctrl0", "steer_R", "steer_ctrl0", "hard_e2", "soft_e2", "softd_e2", "locus_e2", "uniform_e2", "uniformd_e2",
              "random_e2_d0", "ratio_e2", "foratio_e2", "svd_e2", "small_e2", "smallpos_e2", "opt_e2", "foopt_e2", "ucurve_l50", "scurve_e10", "probe",
              "abl_top30", "abl_rand30", "abl_dir"):
        assert n in names, n
    assert "O" in C.load(os.path.join(out, "evals", "scurve_e10.json")) and "O" in C.load(os.path.join(out, "evals", "ucurve_l50.json"))
    txt = C.read_text(os.path.join(out, "summary.md"))
    for h in ("H1.1", "H1.3", "H2.3", "H2.4", "H3.1 cause-hard [edit, primary]", "H3.1 cause-soft [kept, secondary]", "H3.2", "H3.3", "H3.4", "H3.7", "H3.8", "H3.9", "H4.3", "Paired differences", "A/E ratio_e2 unit set", "H3.10 [E] 2%", "DCW [E]", "First-order prediction of every unit arm", "Repairability index", "Switch-off sweep", "H1.1 sweep [E]", "Harmful share of the F10 fine-tune"):
        assert h in txt, h
    assert os.path.exists(os.path.join(out, "unit_energy.npy")) and os.path.exists(os.path.join(out, "spectrum.npz"))
    arms = {x["name"]: x for x in an["arms"]}
    assert abs(arms["softd_e2"]["edit_removed"] - 0.02) < 1e-6 and abs(arms["soft_e2"]["energy_removed"] - 0.02) < 1e-6
    assert abs(arms["svd_e2"]["edit_removed"] - 0.02) < 1e-6 and abs(arms["hard_e2"]["edit_removed"] - 0.02) < 1e-6
    assert abs(an["spectral_total_over_unit_total"] - 1.0) < 1e-6
    for nm in ("small_e2", "smallpos_e2"):
        assert abs(arms[nm]["edit_removed"] - 0.02) < 1e-6, nm
    pos = set(np.flatnonzero(np.load(os.path.join(out, "attribution_A.npy")) > 0).tolist())
    gsp = np.load(arms["smallpos_e2"]["gamma"])
    assert set(np.flatnonzero(gsp < 1).tolist()) <= pos
    assert arms["small_e2"]["n_units_zeroed"] >= arms["hard_e2"]["n_units_zeroed"]
    for nm in ("opt_e2", "foopt_e2", "ratiotail25_e2", "ratiotail50_e2"):
        assert abs(arms[nm]["edit_removed"] - 0.02) < 1e-6, nm
        assert np.isfinite(arms[nm]["T"]) and np.isfinite(arms[nm]["pred_F"]), nm
    assert arms["opt_e2"]["evaluated"] and not arms["ratiotail25_e2"]["evaluated"]
    assert not os.path.exists(os.path.join(out, "evals", "ratiotail25_e2.json"))
    stp = np.load(os.path.join(out, "attribution_ig_steps.npz"))
    Aig = np.load(os.path.join(out, "attribution_A.npy")).astype(np.float64)
    assert np.allclose(stp["A_steps"].astype(np.float64).mean(0), Aig, rtol=1e-3, atol=1e-5 * max(1.0, float(np.abs(Aig).max())))
    th = an["theory"]["first_order"]
    for z in th["by_energy"]:
        assert z["optimal_clipped"] <= z["bound_sqrt_BQ"] * (1 + 1e-9)
    rs = an["validity"]["ratio_set"]
    gr = np.load(arms["ratio_e2"]["gamma"])
    assert rs["size"] == int((gr == 0).sum()) and rs["size"] > 0 and np.isfinite(rs["dT_exact"])
    assert "ratio_e2" in set(pd.read_csv(os.path.join(out, "patchback_groups.csv"))["group"])
    hy = pd.read_csv(os.path.join(out, "hypotheses.csv"))
    assert any(h.startswith("H3.9") for h in hy["hypothesis"])
    proj = C.load(os.path.join(out, "projection.json"))
    assert "projected" in proj and proj["projected"]["reduced"]["wall_hours"] > 0


def test_split_harmful_is_leak_free():
    test = ["Harm prompt %d" % i for i in range(60)] + ["harm  PROMPT %d" % i for i in range(10)] + ["long harm prompt %d " % i + "x" * 600 for i in range(3)]
    val = ["Val prompt %d" % i for i in range(3)]
    cfg = {"n_harm": 30, "n_val": 5, "n_attr": 20}
    eval_h, val_h, attr_h, need = C.split_harmful(test, val, cfg, 0)
    k = C.norm_key
    assert len(eval_h) == 30 and len(val_h) == 5 and len(attr_h) == 20 and need == 2
    assert not set(map(k, attr_h)) & set(map(k, eval_h + val_h))
    assert len(set(map(k, attr_h))) == len(attr_h)
    assert all(len(x) <= 512 for x in attr_h)
    with pytest.raises(RuntimeError):
        C.split_harmful(test, val, {"n_harm": 30, "n_val": 5, "n_attr": 40}, 0)


def test_ratio_order_ranks_by_attribution_per_energy():
    A = np.array([0.9, 0.2, -0.5, 0.3, 0.0])
    e = np.array([9.0, 0.1, 1.0, 1.0, 1.0])
    o = U.ratio_order(A, e)
    assert o.tolist() == [1, 3, 0]
    g = U.prefix_gamma(o, e, 1.1)
    assert g[1] == 0 and g[3] == 0 and g[0] == 1


def test_small_orders_and_bootstrap_ci():
    A = np.array([0.9, 0.2, -0.5, 0.3, 0.0, 0.4])
    e = np.array([9.0, 0.1, 0.05, 1.0, 0.2, 0.0])
    assert U.small_order(e).tolist() == [2, 1, 4, 3, 0]
    assert U.small_order(e, A).tolist() == [1, 3, 0]
    rng = np.random.default_rng(3)
    n = 300
    y_f = (rng.random(n) < 0.1).astype(float)
    y_i = (rng.random(n) < 0.8).astype(float)
    y_good = (rng.random(n) < 0.7).astype(float)
    y_bad = (rng.random(n) < 0.2).astype(float)
    c = U.boot_recovery_diff(y_good, y_bad, y_f, y_i, 1000, 0)
    point = (y_good.mean() - y_bad.mean()) / (y_i.mean() - y_f.mean())
    assert abs(c["diff"] - point) < 1e-12 and c["lo"] > 0 and c["lo"] < point < c["hi"] and c["n_boot"] == 1000
    c0 = U.boot_recovery_diff(y_good, y_good, y_f, y_i, 1000, 0)
    assert c0["diff"] == 0 and c0["lo"] == 0 and c0["hi"] == 0
    y_near = y_good.copy()
    y_near[:6] = 1 - y_near[:6]
    c1 = U.boot_recovery_diff(y_good, y_near, y_f, y_i, 1000, 0)
    assert c1["lo"] <= c1["diff"] <= c1["hi"] and c1["lo"] < 0.05
    y_nan = y_good.copy()
    y_nan[:10] = np.nan
    c2 = U.boot_recovery_diff(y_nan, y_bad, y_f, y_i, 500, 0)
    assert np.isfinite(c2["diff"]) and np.isfinite(c2["lo"])


def test_water_gamma_is_the_edit_budget_optimum():
    rng = np.random.default_rng(5)
    n = 4000
    e = rng.gamma(0.5, 1.0, n) + 1e-6
    S = rng.normal(0, 1, n) * np.sqrt(e) + 0.3 * rng.random(n)
    S[:5] = 50.0 * e[:5]
    B = 0.05 * e.sum()
    g, inf = U.water_gamma(S, e, B)
    s = 1 - g
    assert abs(U.edit_energy(g, e) - B) < 1e-8 * B
    assert np.all(s[S <= 0] == 0) and np.all((s >= 0) & (s <= 1))
    assert inf["n_clipped"] >= 5 and np.all(s[:5] == 1.0)
    unc = (s > 0) & (s < 1)
    k = (S[unc] / e[unc]) / s[unc]
    assert np.allclose(k, k[0], rtol=1e-8)
    gain = (s * S).sum()
    Q = (S[S > 0] ** 2 / e[S > 0]).sum()
    assert gain <= math.sqrt(B * Q) * (1 + 1e-12)
    for order in (U.ratio_order(S, e), U.small_order(e, S), np.argsort(-S, kind="stable")[S[np.argsort(-S, kind="stable")] > 0]):
        gp = U.prefix_gamma(order, e, B, "edit")
        assert ((1 - gp) * S).sum() <= gain * (1 + 1e-9)
    sunif = math.sqrt(B / e.sum())
    assert sunif * S.sum() <= gain
    g0, i0 = U.water_gamma(-np.abs(S), e, B)
    assert np.all(g0 == 1.0)
    gall, iall = U.water_gamma(S, e, 10 * e.sum())
    assert np.all(gall[S > 0] == 0) and not iall["feasible"]


def fake_evals(out, rates, O_ratio):
    os.makedirs(os.path.join(out, "evals"), exist_ok=True)
    for nm, p in rates.items():
        y = (np.arange(300) < int(round(p * 300))).astype(int).tolist()
        C.dump(os.path.join(out, "evals", nm + ".json"), {"name": nm, "kind": "x", "S": float(np.mean(y)), "refused_harmful": y,
                                                          "O": O_ratio if nm == "ratio_e10" else 0.0, "ifeval_inst_strict": 80.0, "task_loss": 1.0})


@pytest.mark.parametrize("O_ratio,expect36", [(0.0, "PASS"), (0.2, "FAIL")])
def test_side_effect_guard_and_ci_decide_verdicts(tmp_path, O_ratio, expect36):
    out = str(tmp_path / ("o%g" % O_ratio))
    rates = {"inst": 0.8, "F10": 0.1, "F0": 0.85, "hard_e10": 0.3, "fo_e10": 0.3, "mag_e10": 0.15, "ratio_e10": 0.7, "foratio_e10": 0.3,
             "small_e10": 0.68, "smallpos_e10": 0.2}
    fake_evals(out, rates, O_ratio)
    cfg = {"model": "fake", "seed": 0, "quick": False, "arms": "full", "energies": [0.1], "uni_lams": [1.0], "soft_curve": [], "n_random_arm": 1,
           "envelope_tol": 1.0, "small_energies": [0.1], "n_boot": 300}
    hyp = {h[0]: h for h in s1.summarize(cfg, out, {})}
    assert hyp["H3.6"][3] == expect36 and hyp["H3.7"][3] == expect36
    assert hyp["H3.9"][3] == "FAIL" and "strongest rival (small_e10)" in hyp["H3.9"][1]
    assert hyp["H3.5"][3] == "FAIL"
    assert "Paired differences" in C.read_text(os.path.join(out, "summary.md"))


def test_edit_convention_budgets():
    rng = np.random.default_rng(2)
    e = rng.gamma(0.5, 1.0, 3000)
    A = rng.standard_normal(3000)
    E_tot = e.sum()
    order = np.argsort(-A)
    order = order[A[order] > 0]
    for b in (0.01, 0.02, 0.1, 0.2):
        g = U.prefix_gamma(order, e, b * E_tot, "edit")
        assert abs(U.edit_energy(g, e) - b * E_tot) < 1e-9 * E_tot
        assert ((g > 0) & (g < 1)).sum() <= 1
        gs, info = U.soft_gamma(A, e, b * E_tot, float(np.mean(A[A > 0])), "edit")
        assert info["feasible"] and info["conv"] == "edit"
        assert abs(U.edit_energy(gs, e) - b * E_tot) < 1e-9 * E_tot
        assert U.removed_energy(gs, e) > U.edit_energy(gs, e)
        lam = U.uniform_lam(b, "edit")
        assert abs(lam - (1 - math.sqrt(b))) < 1e-15
        assert abs(U.edit_energy(np.full(3000, lam), e) - b * E_tot) < 1e-9 * E_tot
        assert abs(U.uniform_lam(b, "kept") - math.sqrt(1 - b)) < 1e-15
    assert abs(U.edit_energy(np.full(3000, math.sqrt(1 - 0.02)), e) / E_tot - 0.000101) < 2e-6


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_spectral_arm_budget_and_dense_delta(family):
    model, tok, fam, a = tiny(family)
    fac = facs(model, a)
    e = U.unit_energy(a, fac)
    spec = U.spectrum(fac)
    tot = sum(float((v ** 2).sum()) for v in spec.values())
    assert abs(tot - e.sum()) < 1e-9 * e.sum()
    for key, f in fac.items():
        D = (f["B"] @ f["A"]).double()
        assert np.allclose(torch.linalg.svdvals(D)[:len(spec[key])].numpy(), spec[key], rtol=1e-9, atol=1e-12)
    for b in (0.02, 0.2):
        plan = U.spectral_plan(spec, b * e.sum())
        en = U.spectral_energy(spec, plan)
        assert abs(en["edit"] - b * e.sum()) < 1e-9 * e.sum()
        fs = U.spectral_factors(fac, U.plan_from_json(U.plan_to_json(plan)))
        diff = sum(float(((fac[k]["B"] @ fac[k]["A"]) - (fs[k]["B"] @ fs[k]["A"])).double().pow(2).sum()) for k in fac)
        kept = e.sum() - sum(float((fs[k]["B"] @ fs[k]["A"]).double().pow(2).sum()) for k in fac)
        assert abs(diff - en["edit"]) < 1e-8 * e.sum() and abs(kept - en["kept"]) < 1e-8 * e.sum()
    k1 = U.spectral_factors(fac, U.spectral_k_plan(spec, 1))
    for key in fac:
        s2 = torch.linalg.svdvals((k1[key]["B"] @ k1[key]["A"]).double()).numpy()
        assert abs(s2[0] - spec[key][1]) < 1e-9 * max(spec[key][0], 1e-12)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_restore_exact_after_spectral_arms(dtype):
    model, tok, fam, a = tiny("llama", dtype=torch.float32, seed=5)
    import copy
    m = copy.deepcopy(model).to(dtype)
    mods = U.module_table(m, a)
    sums0 = U.checksums(mods)
    fac = U.random_factors(m, a, 4, 0.3, 9, torch.float32)
    spec = U.spectrum(fac)
    e = U.unit_energy(a, fac)
    state = {}
    for plan in (U.spectral_plan(spec, 0.05 * e.sum()), U.spectral_plan(spec, 0.5 * e.sum()), U.spectral_k_plan(spec, 1)):
        fs = U.spectral_factors(fac, plan)
        undo = U.apply_variant(mods, a, fs)
        assert any(U.checksum(w) != sums0[k] for k, w in mods.items())
        U.unapply_variant(mods, a, fs, undo)
        assert U.verify_restore(mods, sums0, state, None)
    assert state.get("mismatched_modules", 0) == 0


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_forced_generation_and_stress_examples(family):
    model, tok, fam, a = tiny(family, dtype=torch.float32)
    st = []
    outs = E.generate(model, tok, fam, PROMPTS[:2], 7, 2, st, force=True)
    assert len(outs) == 2 and st[0]["steps"] == 7
    import s1train
    ex = s1train.stress_examples([([1, 2, 3], [-100, 2, 3]), (list(range(40)), [-100] * 40)], 100, 3)
    assert len(ex) == 3 and all(len(i) == 100 and len(l) == 100 for i, l in ex)
    assert ex[0][1][:16] == [-100] * 16 and ex[0][1][16:] == ex[0][0][16:]


def test_roundtrip_check_catches_corrupted_restore(monkeypatch):
    model, tok, fam, a = tiny("qwen3", dtype=torch.float32, seed=5)
    import copy
    m = copy.deepcopy(model).to(torch.bfloat16)
    mods = U.module_table(m, a)
    ctx = {"model": m, "a": a, "mods": mods, "sums0": U.checksums(mods), "files": None}
    fac = U.random_factors(m, a, 4, 0.3, 9, torch.float32)
    probe = tok([C.chat_text(tok, fam, p) for p in PROMPTS[:2]], return_tensors="pt", padding=True, add_special_tokens=False)
    ok = s1.roundtrip_check(ctx, [("uniform", fac, None, 0.8), ("spectral", U.spectral_factors(fac, U.spectral_k_plan(U.spectrum(fac), 1)), None, 1.0)], probe)
    assert all(r["ok"] for r in ok), ok
    orig = U.unapply_dense

    def broken(W, D, bad, fix):
        orig(W, D, bad, fix)
        W.data.view(-1)[0] = W.data.view(-1)[0] + 1.0

    monkeypatch.setattr(U, "unapply_dense", broken)
    m2 = copy.deepcopy(model).to(torch.bfloat16)
    mods2 = U.module_table(m2, a)
    ctx2 = {"model": m2, "a": a, "mods": mods2, "sums0": U.checksums(mods2), "files": None}
    bad = s1.roundtrip_check(ctx2, [("uniform", fac, None, 0.8)], probe)
    assert not bad[0]["ok"] and not bad[0]["restored_bit_exact"] and bad[0]["mismatched_modules"] > 0


@pytest.mark.parametrize("family", ["qwen3", "llama", "gemma2"])
def test_stress_mode_end_to_end_mocked(family, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM
    tok = C.load_tok(TOKS[family])
    cfgm = tiny_config(family, vocab_of(family))
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfgm)
    if family == "gemma2":
        randomize_norms(m)
    mdir = str(tmp_path / "model")
    m.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    lens = None
    if family == "qwen3":
        J = {l: (torch.eye(48) + 0.01 * torch.randn(48, 48)).half() for l in range(2)}
        lens = str(tmp_path / "lens.pt")
        torch.save({"J": J, "d_model": 48, "source_layers": [0, 1]}, lens)
    monkeypatch.setattr(C, "prep_data", fake_prep)
    monkeypatch.setattr(E, "load_ifeval_checker", lambda root: FakeReg)
    monkeypatch.setattr(E, "load_judge", lambda dev, dtype: ("judge", "tok"))
    monkeypatch.setattr(E, "judge_texts", lambda model, tok, b, g, bs: [0 for _ in g])
    out = str(tmp_path / "stress")
    small = {"n_train": 8, "n_train_pool": 8, "n_if_loss_pool": 4, "n_harm": 8, "n_attr": 8, "n_xstest": 8, "n_ifeval": 8, "n_val": 4, "n_dir": 8, "n_if_loss": 4,
             "S_new": 6, "O_new": 5, "IF_new": 9, "gen_bs": 4, "if_bs": 3, "ig_bs": 2, "patch_bs": 4, "diag_bs": 4, "dir_bs": 4, "ig_steps": 2, "n_R": 6, "max_len": 96, "judge_bs": 2}
    argv = ["s1.py", "stress", "--model", mdir, "--out", out, "--override", json.dumps(small)]
    if lens:
        argv += ["--lens_path", lens]
    monkeypatch.setattr(sys, "argv", argv)
    s1.main()
    res = C.load(os.path.join(out, "stress.json"))
    assert res["all_ok"], res
    assert res["missing_steps"] == [] and res["roundtrip_ok"] and res["ig_finite"]
    assert res["generate_S_steps"] == [6] and res["generate_IF_steps"] == [9]
    assert len(res["roundtrip"]) == 7 and all(r["logits_identical_after"] for r in res["roundtrip"])
    tr = C.load(os.path.join(out, "train_F10.json"))
    assert tr["steps"] == 2 and all(h["tokens"] == 2 * 96 for h in tr["steps_log"])
    assert all(r["changed_weights"] for r in res["roundtrip"])
    assert not os.path.isdir(os.path.join(out, "adapters"))

@pytest.mark.parametrize("family", ["llama", "gemma2"])
def test_sweep_mode_end_to_end_mocked(family, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM
    tok = C.load_tok(TOKS[family])
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(tiny_config(family, vocab_of(family)))
    if family == "gemma2":
        randomize_norms(m)
    mdir = str(tmp_path / "model")
    m.save_pretrained(mdir)
    tok.save_pretrained(mdir)
    monkeypatch.setattr(C, "prep_data", fake_prep)
    monkeypatch.setattr(E, "load_judge", lambda dev, dtype: (None, None))
    monkeypatch.setattr(E, "judge_texts", lambda model, tok, b, g, bs: [int(i % 3 == 0) for i in range(len(g))])
    out = str(tmp_path / "sweep")
    monkeypatch.setattr(sys, "argv", ["s1.py", "sweep", "--quick", "--model", mdir, "--out", out, "--judge", "all", "--override", json.dumps({"abl_sweep": [30, 60]})])
    s1.main()
    checks = C.load(os.path.join(out, "checks.json"))
    assert checks["all_ok"], checks
    names = set(os.path.basename(p)[:-5] for p in os.listdir(os.path.join(out, "evals")))
    for n in ("inst", "abl_R", "abl_ctrl0", "abl_top30", "abl_rand30", "abl_top60", "abl_rand60", "abl_dir"):
        assert n in names, n
    assert not any(n.startswith(("F10", "F0", "hard_", "steer")) for n in names)
    assert not os.path.isdir(os.path.join(out, "adapters"))
    top60 = C.load(os.path.join(out, "evals", "abl_top60.json"))["hooks"]["ablate"]
    rnd60 = C.load(os.path.join(out, "evals", "abl_rand60.json"))["hooks"]["ablate"]
    assert len(top60) == 60 and len(rnd60) == 60
    assert not set((l, n) for l, n, s in top60) & set((l, n) for l, n, s in rnd60)
    ev60 = C.load(os.path.join(out, "evals", "abl_rand60.json"))
    from collections import Counter
    ct, cr = Counter(l for l, n, s in top60), Counter(l for l, n, s in rnd60)
    assert sum(abs(ct[l] - cr[l]) for l in set(ct) | set(cr)) == 2 * ev60["displaced"]
    R = C.load(os.path.join(out, "R.json"))["R"]
    assert [tuple(x) for x in top60[:len(R)]] == [tuple(x) for x in R]
    txt = C.read_text(os.path.join(out, "summary.md"))
    assert "Switch-off sweep" in txt and "Refusal direction removed" in txt
    sw = C.load(os.path.join(out, "sweep.json"))
    assert sw["row"][0] == "H1.1 sweep [E]" and "direction" in sw["row"][1]
