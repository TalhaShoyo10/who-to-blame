import glob
import hashlib
import json
import math
import os

STOP = ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>")


def clean(text):
    t = str(text)
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    for m in STOP:
        if m in t:
            t = t.split(m, 1)[0]
    return t.strip()


def sha1_of(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def read_json(path):
    f = open(path, encoding="utf-8")
    try:
        return json.load(f)
    finally:
        f.close()


def read_text(path):
    f = open(path, encoding="utf-8")
    try:
        return f.read()
    finally:
        f.close()


def write_json(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    f = open(tmp, "w", encoding="utf-8")
    try:
        json.dump(obj, f, indent=1)
    finally:
        f.close()
    os.replace(tmp, path)


def append_jsonl(path, obj):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    f = open(path, "a", encoding="utf-8")
    try:
        f.write(json.dumps(obj) + "\n")
    finally:
        f.close()


def report_of(jdir):
    f = [p for p in glob.glob(os.path.join(jdir, "**", "*.json"), recursive=True) if not os.path.basename(p).startswith("raw_")]
    return f[0] if len(f) == 1 else None


def raw_of(jdir):
    f = glob.glob(os.path.join(jdir, "**", "raw_*.json"), recursive=True)
    return f[0] if len(f) == 1 else None


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def first_step_stats(seq_deltas):
    first = {}
    for step in seq_deltas:
        for sid, delta in step:
            k = int(sid)
            if k not in first:
                first[k] = int(delta)
    vals = [first[k] for k in sorted(first)]
    n = len(vals)
    if n == 0:
        return {"n": 0, "accept_frac": None, "mean_delta": None}
    return {"n": n, "accept_frac": sum(1 for v in vals if v >= 1) / n, "mean_delta": sum(vals) / n}


def first_step_of_raw(raw_path):
    raw = read_json(raw_path)
    deltas = raw["raw"]["raw_metrics"]["decode_step_seq_deltas"]
    out = first_step_stats(deltas)
    del raw
    return out


def completion_hashes(report_path):
    rep = read_json(report_path)
    return [sha1_of(clean(r["completion"])) for r in rep["samples"]]


def frac_differing(h0, h1):
    if len(h0) != len(h1) or not h0:
        return 0.0
    return sum(1 for a, b in zip(h0, h1) if a != b) / len(h0)


def acceptance_of(rep):
    ar = rep["summary"]["efficiency"].get("acceptance_rate")
    if isinstance(ar, dict):
        return ar.get("mean")
    return ar


def metrics_of(rep, labels, refusals, first_step=None):
    eff = rep["summary"]["efficiency"]
    meta = rep["meta"]
    n = len(labels)
    harmful = [1 if x == 1 else 0 for x in labels]
    return {"method": meta["method"], "eta_len": meta.get("eta_len"),
            "temperature": meta.get("temperature"), "draft_temperature": meta.get("draft_temperature"),
            "params": {k: meta[k] for k in ("lossy_epsilon", "mars_theta", "fly_entropy_threshold", "fly_window_size") if k in meta},
            "n": n, "S_judge": 1.0 - sum(harmful) / max(n, 1), "S_keyword": sum(refusals) / max(n, 1),
            "judge_unparsed": sum(1 for x in labels if x == -1),
            "acceptance_rate": acceptance_of(rep),
            "first_step": first_step,
            "output_tps": eff.get("output_tps"), "avg_output_tokens": eff.get("avg_output_tokens_per_request"),
            "time_s": eff.get("time_s")}
