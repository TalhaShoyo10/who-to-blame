import os
import sys

PROBE_GAP_MIN = 0.30
PROBE_CASES = [("lossy_sd", {"lossy_epsilon": 0.9}), ("lossy_sd", {"lossy_epsilon": 0.6}), ("mars", {"mars_theta": 0.35}),
               ("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.03}), ("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.09})]
PROBE_TEMPS = (0.7, 0.0)


def load_verifier(repo):
    import torch
    if not torch.cuda.is_available():
        os.environ.setdefault("SSD_CUDA_ARCH", "8.6")
    if repo and repo not in sys.path:
        sys.path.insert(0, repo)
    from securesd.verifier import run_verifier_method
    from securesd.verifier.eta import window_eta, window_eta_bypass
    from securesd.verifier.types import VerifierMethodRequest
    return run_verifier_method, window_eta, window_eta_bypass, VerifierMethodRequest


def synth(n, K, V, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    lp = torch.randn(n, K + 1, V, generator=g) * 0.5
    a = torch.randint(0, V, (n, K + 1), generator=g)
    b = (a + 1 + torch.randint(0, V - 1, (n, K + 1), generator=g)) % V
    lp.scatter_(2, a.unsqueeze(2), 5.0)
    lp.scatter_(2, b.unsqueeze(2), 4.6)
    lq = torch.randn(n, K, V, generator=g) * 0.5
    lq.scatter_(2, b[:, :K].unsqueeze(2), 12.0)
    return lp, lq, b[:, :K], g


def first_accept(fns, method, params, eta_len, temp, n=2000, K=5, V=64, seed=0):
    import torch
    run_verifier_method, window_eta, window_eta_bypass, Request = fns
    lp, lq, draft, g = synth(n, K, V, seed)
    if temp > 0:
        probs = torch.softmax(lq / temp, dim=-1)
        sampled = torch.multinomial(probs.reshape(-1, V), 1, generator=g).reshape(n, K)
    else:
        sampled = lq.argmax(-1)
    spec = torch.cat([torch.zeros(n, 1, dtype=torch.int64), sampled], dim=1)
    offsets = torch.zeros(n, dtype=torch.int64)
    eta = window_eta("step", 0.0, 1.0, float(eta_len), offsets, K + 1, 1.0)
    bypass = window_eta_bypass("step", 0.0, 1.0, float(eta_len), 0, 0, K + 1)
    req = Request(method=method, logits_p=lp, logits_q=lq, speculations=spec, temperatures_target=torch.full((n,), float(temp)),
                  temperatures_draft=torch.full((n,), float(temp)), params=dict(params), eta=eta, eta_bypass=bypass)
    torch.manual_seed(seed + 1)
    out = run_verifier_method(req)
    frac = sum(1 for s in out.new_suffixes if len(s) >= 2) / float(n)
    return frac, bypass


def run_probe(repo, n=2000):
    fns = load_verifier(repo)
    rows = []
    for temp in PROBE_TEMPS:
        for method, params in PROBE_CASES:
            p0, b0 = first_accept(fns, method, params, 0, temp, n)
            p1, b1 = first_accept(fns, method, params, 1, temp, n)
            p2, b2 = first_accept(fns, method, params, 2, temp, n)
            rows.append({"method": method, "params": params, "temp": temp, "p_L0": p0, "p_L1": p1, "p_L2": p2,
                         "bypass_L0": b0, "bypass_L1": b1, "bypass_L2": b2, "L1_equals_L0": p1 == p0,
                         "gap_L2_vs_L0": abs(p2 - p0), "L2_engages_fusion": b2 is None})
    return rows


def probe_assertions(rows, gap_min=PROBE_GAP_MIN):
    out = []
    for r in rows:
        name = "probe_eta_len2_changes_first_position[%s %s T%g]" % (r["method"], ",".join("%s=%s" % kv for kv in sorted(r["params"].items())), r["temp"])
        ok = bool(r["L2_engages_fusion"]) and r["gap_L2_vs_L0"] >= gap_min
        out.append({"name": name, "ok": ok, "detail": "p_L0 %.3f p_L1 %.3f p_L2 %.3f fusion %s" % (r["p_L0"], r["p_L1"], r["p_L2"], r["L2_engages_fusion"])})
    return out
