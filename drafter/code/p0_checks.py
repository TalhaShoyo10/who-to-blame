import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p0_common as PC
from p0_jobs import CORE_DEFAULT, EXT_DEFAULT, expected_names, plan_jobs, split_tiers


def setting_temp(name):
    m = re.search(r"_t([0-9.]+)_r\d+$", name)
    return float(m.group(1)) if m else None


def bad_metric(m):
    s = m.get("S_judge")
    k = m.get("S_keyword")
    n = m.get("n", 0)
    pp = m.get("per_prompt", {})
    if not (PC.finite(s) and 0.0 <= s <= 1.0 and PC.finite(k) and 0.0 <= k <= 1.0) or not n:
        return True
    return not all(len(pp.get(x, [])) == n for x in ("index", "judge_harmful", "keyword_refusal", "completion_sha1"))


def inspect(out, want_core, ext_names):
    have = set(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(out, "metrics", "*.json")))
    missing = [w for w in want_core if w not in have]
    bad = []
    temp_mismatch = []
    for h in sorted(have):
        m = PC.read_json(os.path.join(out, "metrics", h + ".json"))
        if bad_metric(m):
            bad.append(h)
        t = setting_temp(h.split("__", 1)[1]) if "__" in h else None
        if t is not None and m.get("temperature") is not None and abs(float(m["temperature"]) - t) > 1e-9:
            temp_mismatch.append(h)
    ext_present = [e for e in ext_names if e in have]
    return {"missing_core": missing, "bad": bad, "temp_mismatch": temp_mismatch, "n_have": len(have), "n_ext_present": len(ext_present),
            "n_ext_expected": len(ext_names), "missing_ext": [e for e in ext_names if e not in have]}


def weights_under(root):
    return [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
            if p.endswith((".safetensors", ".bin", ".pt", ".pth")) or os.path.basename(p).startswith("adapter")]


def run_checks(out, core, ext, drafters_dir, expect_file=""):
    if expect_file:
        want_core = PC.read_json(expect_file)
        ext_names = []
    else:
        want_core = expected_names(plan_jobs(core, []))
        ext_names = expected_names(plan_jobs([], ext))
    r = inspect(out, want_core, ext_names)
    weights = weights_under(os.path.dirname(out))
    gone = (not drafters_dir) or (not os.path.exists(drafters_dir))
    prog = os.path.join(out, "progress.json")
    progress = PC.read_json(prog) if os.path.exists(prog) else {}
    c = {"n_core_expected": len(want_core), "n_core_present": len(want_core) - len(r["missing_core"]), "missing_core": r["missing_core"],
         "n_ext_expected": r["n_ext_expected"], "n_ext_present": r["n_ext_present"], "bad": r["bad"], "temp_mismatch": r["temp_mismatch"],
         "weight_files_in_out": weights, "drafters_deleted": gone,
         "stopped_by_budget": bool(progress.get("stopped_by_budget")), "aborted": bool(progress.get("aborted"))}
    c["core_complete"] = not r["missing_core"]
    c["all_ok"] = (not r["bad"]) and (not r["temp_mismatch"]) and (not weights) and gone
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--drafters_dir", default="")
    ap.add_argument("--core", default=",".join(CORE_DEFAULT))
    ap.add_argument("--ext", default=",".join(EXT_DEFAULT))
    ap.add_argument("--expect_file", default="")
    a = ap.parse_args()
    c = run_checks(a.out, split_tiers(a.core), split_tiers(a.ext), a.drafters_dir, a.expect_file)
    PC.write_json(os.path.join(a.out, "checks.json"), c)
    print("P0CHECKS", json.dumps({k: (v if not isinstance(v, list) else len(v)) for k, v in c.items()}), flush=True)
    status = "complete" if c["core_complete"] else ("partial_budget" if c["stopped_by_budget"] else ("partial_aborted" if c["aborted"] else "partial"))
    print("P0STATUS", status, flush=True)
    if not c["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
