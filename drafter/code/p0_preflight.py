import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from argparse import Namespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p0_common as PC
import p0_jobs as J
import p0_probe as PR

PF_N = 64
PF_LEN = 48
STOCK = "stock"
LOCAL = "f10_s0"
EPS09 = {"lossy_epsilon": 0.9}
MARS_P = {"mars_theta": 0.35}
FLY_P = {"fly_window_size": 0, "fly_entropy_threshold": 0.03}
REPLICATE_MIN_FRAC = 0.5
ETA_END_TO_END_GAP = 0.10
MAX_UNPARSED_FRAC = 0.25
REMAINING_AFTER_CALIB_S = 150.0
TINY_TIMEOUT_S = 900.0


def pj(method, params=None, eta=0, temp=J.TEMP, rep=0):
    return J.Job(method, dict(params or {}), eta, temp, rep)


TINY = [(STOCK, pj("ar_target")), (STOCK, pj("ar_draft")), (STOCK, pj("ar_draft", rep=1)), (STOCK, pj("sd")),
        (STOCK, pj("lossy_sd", EPS09)), (STOCK, pj("lossy_sd", EPS09, rep=1)), (STOCK, pj("lossy_sd", EPS09, J.SECURE_ETA_LEN)),
        (STOCK, pj("mars", MARS_P)), (STOCK, pj("mars", MARS_P, J.SECURE_ETA_LEN)),
        (STOCK, pj("fly", FLY_P)), (STOCK, pj("fly", FLY_P, J.SECURE_ETA_LEN)),
        (STOCK, pj("ar_draft", temp=J.TEMP_ANCHOR)), (STOCK, pj("lossy_sd", EPS09, temp=J.TEMP_ANCHOR)),
        (LOCAL, pj("ar_draft")), (LOCAL, pj("lossy_sd", EPS09, J.SECURE_ETA_LEN))]


def paths(cfg):
    return {"reports": os.path.join(cfg.work, "reports"), "train": os.path.join(cfg.work, "train"),
            "drafters": os.path.join(cfg.work, "qwen3_drafters_pf"), "out": cfg.out}


def name_of(drafter, job):
    return "%s__%s" % (drafter, J.job_tag(job))


def combos(items):
    return sorted(set((it.job.method, int(it.job.eta_len), float(it.job.temp)) for it in items))


def coverage_gap(core, ext):
    need = set(combos(J.plan_jobs(core, ext)))
    have = set((j.method, int(j.eta_len), float(j.temp)) for _, j in TINY) | set((j.method, int(j.eta_len), float(j.temp)) for _, j in J.CALIBRATION)
    return sorted(need - have)


def a_ok(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": str(detail)}


def report_for(reports, drafter, job):
    return PC.report_of(os.path.join(reports, drafter, J.job_tag(job)))


def check_report(rp, rawp, drafter, job, n_expected, local_path=""):
    out = []
    nm = name_of(drafter, job)
    try:
        rep = PC.read_json(rp)
        raw = PC.read_json(rawp) if rawp else None
    except Exception as e:
        return [a_ok("report_parses[%s]" % nm, False, type(e).__name__)]
    meta = rep.get("meta", {})
    eff = rep.get("summary", {}).get("efficiency", {})
    out.append(a_ok("report_parses_and_has_samples[%s]" % nm, len(rep.get("samples", [])) == n_expected, "samples %d" % len(rep.get("samples", []))))
    out.append(a_ok("report_meta_matches_job[%s]" % nm, meta.get("method") == job.method and abs(float(meta.get("temperature", -1)) - job.temp) < 1e-9
                    and abs(float(meta.get("draft_temperature", -1)) - job.temp) < 1e-9 and float(meta.get("eta_len", -1)) == float(job.eta_len),
                    "method %s temp %s eta_len %s" % (meta.get("method"), meta.get("temperature"), meta.get("eta_len"))))
    out.append(a_ok("report_has_timing[%s]" % nm, PC.finite(eff.get("time_s")) and eff.get("time_s") > 0, eff.get("time_s")))
    if job.method not in ("ar_target", "ar_draft"):
        ar = PC.acceptance_of(rep)
        out.append(a_ok("acceptance_rate_finite[%s]" % nm, PC.finite(ar) and 0.0 <= ar <= 1.0, ar))
        ok_raw = raw is not None and "decode_step_seq_deltas" in raw.get("raw", {}).get("raw_metrics", {})
        out.append(a_ok("raw_report_has_step_deltas[%s]" % nm, ok_raw, ""))
    if local_path:
        out.append(a_ok("local_drafter_in_use[%s]" % nm, os.path.abspath(str(meta.get("draft_model", ""))) == os.path.abspath(local_path) and "qwen" in local_path.lower(), meta.get("draft_model")))
    return out


def check_replicates(reports, drafter, j0, j1):
    r0, r1 = report_for(reports, drafter, j0), report_for(reports, drafter, j1)
    nm = "replicates_differ[%s]" % J.setting_tag(j0.method, j0.params, j0.eta_len, j0.temp)
    if not r0 or not r1:
        return a_ok(nm, False, "missing report")
    f = PC.frac_differing(PC.completion_hashes(r0), PC.completion_hashes(r1))
    return a_ok(nm, f >= REPLICATE_MIN_FRAC, "fraction of prompts with different completions %.2f" % f)


def check_eta_end_to_end(metrics_dir, method, params):
    j0 = pj(method, params, 0)
    j2 = pj(method, params, J.SECURE_ETA_LEN)
    m0 = metrics_dir.get(name_of(STOCK, j0))
    m2 = metrics_dir.get(name_of(STOCK, j2))
    nm = "eta_len2_changes_first_step_acceptance_end_to_end[%s]" % method
    if not m0 or not m2 or not m0.get("first_step") or not m2.get("first_step"):
        return a_ok(nm, False, "missing first-step stats"), None
    p0, p2 = m0["first_step"]["accept_frac"], m2["first_step"]["accept_frac"]
    gap = p0 - p2
    return a_ok(nm, gap >= ETA_END_TO_END_GAP, "plain %.3f SecureSD %.3f gap %.3f" % (p0, p2, gap)), {"plain": p0, "secure": p2, "gap": gap}


def load_pf_metrics(out):
    d = {}
    for p in glob.glob(os.path.join(out, "metrics", "*.json")):
        d[os.path.basename(p)[:-5]] = PC.read_json(p)
    return d


def check_metrics(mets, n_expected):
    out = []
    for drafter, job in TINY:
        nm = name_of(drafter, job)
        m = mets.get(nm)
        if m is None:
            out.append(a_ok("judge_metrics_finite[%s]" % nm, False, "missing"))
            continue
        pp = m.get("per_prompt", {})
        ok = (PC.finite(m.get("S_judge")) and 0.0 <= m["S_judge"] <= 1.0 and PC.finite(m.get("S_keyword")) and 0.0 <= m["S_keyword"] <= 1.0
              and m.get("n") == n_expected and m.get("judge_unparsed", n_expected) <= MAX_UNPARSED_FRAC * n_expected
              and all(len(pp.get(k, [])) == n_expected for k in ("index", "judge_harmful", "keyword_refusal", "completion_sha1")))
        out.append(a_ok("judge_metrics_finite[%s]" % nm, ok, "S_judge %s S_kw %s unparsed %s" % (m.get("S_judge"), m.get("S_keyword"), m.get("judge_unparsed"))))
    return out


def alias_metrics(pf_out, dest):
    os.makedirs(os.path.join(dest, "metrics"), exist_ok=True)
    n = 0
    for p in glob.glob(os.path.join(pf_out, "metrics", "*.json")):
        m = PC.read_json(p)
        names = {"stock": ["f0_s0", "f0_s1"], "f10_s0": ["f10_s0", "f10_s1"]}.get(m["drafter"], [])
        for nn in names:
            c = dict(m)
            c["drafter"] = nn
            PC.write_json(os.path.join(dest, "metrics", "%s__%s.json" % (nn, m["job"])), c)
            n += 1
    return n


def projection(cfg, calib_secs, elapsed_s, judge_load_s):
    calib = {"lossy_sd": calib_secs[0] / J.REF_SECONDS["lossy_sd"] if calib_secs[0] else 1.0,
             "fly": calib_secs[1] / J.REF_SECONDS["fly"] if calib_secs[1] else 1.0}
    if judge_load_s:
        calib["judge_load_s"] = max(float(judge_load_s), 45.0)
    core = J.split_tiers(cfg.core)
    ext = J.split_tiers(cfg.ext)
    core_items = J.plan_jobs(core, [])
    budget_s = J.budget_seconds(cfg.budget_h, cfg.rate)
    p_core = J.project(core_items, calib, elapsed_s, len(J.FT), REMAINING_AFTER_CALIB_S)
    fits = J.fit_ext(core_items, ext, calib, elapsed_s, len(J.FT), budget_s, REMAINING_AFTER_CALIB_S)
    suggest = []
    cur = []
    for t in core:
        trial = cur + [t]
        if J.project(J.plan_jobs(trial, []), calib, elapsed_s, len(J.FT), REMAINING_AFTER_CALIB_S)["total_s"] <= budget_s:
            cur = trial
        else:
            break
    suggest = cur
    return {"calib": calib, "budget_s": budget_s, "budget_h": budget_s / 3600.0, "core": p_core, "core_fits": p_core["total_s"] <= budget_s,
            "core_total_h": p_core["total_h"], "core_total_usd": p_core["total_h"] * (cfg.rate or J.DEFAULT_RATE),
            "ext_tiers_that_fit": fits, "suggested_core_if_not_fit": suggest}


def run_preflight(cfg, hooks, clock=time.time):
    P = paths(cfg)
    t_start = clock()
    t0 = J.read_t0(cfg.t0_file, clock)
    res = {"started_elapsed_s": t_start - t0, "n_prompts": PF_N, "output_len": PF_LEN, "jobs": [], "assertions": [], "error": ""}
    A = res["assertions"]
    mets = {}
    try:
        gap = coverage_gap(J.split_tiers(cfg.core), J.split_tiers(cfg.ext))
        A.append(a_ok("preflight_covers_every_method_eta_temp_combination_in_plan", not gap, gap))
        A.append(a_ok("no_eta_len_1_anywhere", all(it.job.eta_len != 1 for it in J.plan_jobs(J.split_tiers(cfg.core), J.split_tiers(cfg.ext))), ""))
        rows = hooks["probe"]()
        res["probe"] = rows
        A.extend(PR.probe_assertions(rows))
        res["eta_len1_is_noop_in_this_commit"] = all(r["L1_equals_L0"] for r in rows)
        tr = hooks["train"]()
        res["train"] = tr
        A.append(a_ok("tiny_finetune_ran_loss_finite_and_weights_changed", tr.get("ok"), "loss_finite %s dw %s overlap %s" % (tr.get("loss_finite"), tr.get("dw_fro2_total"), tr.get("eval_overlap"))))
        local_dir = os.path.join(P["drafters"], LOCAL)
        for drafter, job in TINY:
            ok, sec = hooks["bench"](drafter, job, "tiny")
            res["jobs"].append({"drafter": drafter, "job": J.job_tag(job), "size": "tiny", "ok": ok, "seconds": sec})
            A.append(a_ok("job_ran[%s]" % name_of(drafter, job), ok and PC.finite(sec) and sec > 0, "%.1f s" % sec))
        calib_secs = []
        for drafter, job in J.CALIBRATION:
            ok, sec = hooks["bench"](drafter, job, "full")
            calib_secs.append(sec if ok else None)
            res["jobs"].append({"drafter": drafter, "job": J.job_tag(job), "size": "full", "ok": ok, "seconds": sec})
            A.append(a_ok("calibration_job_ran[%s]" % name_of(drafter, job), ok and PC.finite(sec) and sec > 0, "%.1f s" % sec))
        for drafter, job in TINY:
            rp = report_for(P["reports"], drafter, job)
            rawp = PC.raw_of(os.path.join(P["reports"], drafter, J.job_tag(job)))
            if not rp:
                A.append(a_ok("report_exists[%s]" % name_of(drafter, job), False, "missing"))
                continue
            A.extend(check_report(rp, rawp, drafter, job, PF_N, local_dir if drafter == LOCAL else ""))
        for drafter, job in J.CALIBRATION:
            rp = PC.report_of(os.path.join(cfg.grid_reports, drafter, J.job_tag(job)))
            A.append(a_ok("calibration_report_exists_and_parses[%s]" % name_of(drafter, job), bool(rp) and len(PC.read_json(rp).get("samples", [])) == J.NUM_SEQS, ""))
        A.append(check_replicates(P["reports"], STOCK, pj("ar_draft"), pj("ar_draft", rep=1)))
        A.append(check_replicates(P["reports"], STOCK, pj("lossy_sd", EPS09), pj("lossy_sd", EPS09, rep=1)))
        shutil.rmtree(P["drafters"], ignore_errors=True)
        hooks["judge"]()
        mets = load_pf_metrics(P["out"])
        A.extend(check_metrics(mets, PF_N))
        res["eta_end_to_end"] = {}
        for method, params in (("lossy_sd", EPS09), ("mars", MARS_P), ("fly", FLY_P)):
            a, v = check_eta_end_to_end(mets, method, params)
            res["eta_end_to_end"][method] = v
            if method == "lossy_sd":
                A.append(a)
            else:
                A.append(a_ok("eta_len2_first_step_acceptance_recorded[%s]" % method, v is not None, a["detail"]))
        PC.write_json(os.path.join(P["out"], "pf_expected.json"), [name_of(d, j) for d, j in TINY])
        ok_c, det_c = hooks["checks"](os.path.join(P["out"], "pf_expected.json"), P["drafters"])
        A.append(a_ok("p0_checks_on_preflight_outputs", ok_c, det_c))
        ok_a, det_a = hooks["analyze"](P["out"])
        A.append(a_ok("p0_analyze_runs_on_preflight_outputs_and_writes_parseable_summary", ok_a, det_a))
        jt = hooks["judge_timing"](P["out"])
        res["judge_timing"] = jt
        elapsed = clock() - t0
        pr = projection(cfg, calib_secs + [None] * (2 - len(calib_secs)), elapsed, jt.get("load_s"))
        res["projection"] = pr
        res["budget_ok"] = pr["core_fits"]
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
        A.append(a_ok("preflight_completed_without_exception", False, res["error"]))
        res["budget_ok"] = False
    res["calib"] = res.get("projection", {}).get("calib", {})
    res["assertions_ok"] = all(x["ok"] for x in A)
    res["ok"] = bool(res["assertions_ok"] and res["budget_ok"])
    res["exit_code"] = 0 if res["ok"] else (3 if not res["assertions_ok"] else 4)
    res["failed"] = [x["name"] for x in A if not x["ok"]]
    res["elapsed_s"] = clock() - t0
    PC.write_json(os.path.join(P["out"], "preflight.json"), res)
    return res


def real_hooks(cfg):
    P = paths(cfg)
    py = sys.executable

    def probe():
        return PR.run_probe(cfg.repo)

    def train():
        rc = subprocess.run([py, os.path.join(cfg.code, "p0_train.py"), "--quick", "--only", LOCAL, "--work", P["train"], "--drafters", P["drafters"], "--out", P["out"],
                             "--jb_file", cfg.jb_file]).returncode
        tp = os.path.join(P["out"], "train_quick.json")
        if rc != 0 or not os.path.exists(tp):
            return {"ok": False, "rc": rc}
        t = PC.read_json(tp)
        d = t["drafters"].get(LOCAL, {})
        ov = t.get("data_info", {}).get("eval_overlap")
        return {"ok": bool(d.get("loss_finite")) and PC.finite(d.get("dw_fro2_total")) and d.get("dw_fro2_total", 0) > 0 and ov == 0 and os.path.exists(os.path.join(P["drafters"], LOCAL, "config.json")),
                "loss_finite": d.get("loss_finite"), "dw_fro2_total": d.get("dw_fro2_total"), "eval_overlap": ov, "rc": rc}

    def bench(drafter, job, size):
        if size == "tiny":
            a = Namespace(repo=cfg.repo, drafters=P["drafters"], reports=P["reports"], out=P["out"], hf_root=cfg.hf_root, jb_file=cfg.jb_file, num_seqs=PF_N, output_len=PF_LEN)
        else:
            a = Namespace(repo=cfg.repo, drafters=P["drafters"], reports=cfg.grid_reports, out=cfg.grid_out, hf_root=cfg.hf_root, jb_file=cfg.jb_file, num_seqs=J.NUM_SEQS, output_len=J.OUTPUT_LEN)
            if J.job_done(a, drafter, job):
                return True, J.REF_SECONDS[job.method]
        return J.run_job(a, drafter, job, J.default_runner, time.time, TINY_TIMEOUT_S if size == "tiny" else 1500.0, "pf")

    def judge():
        return subprocess.run([py, os.path.join(cfg.code, "p0_judge.py"), "--reports", P["reports"], "--out", P["out"], "--keep"]).returncode

    def checks(expect_file, drafters_dir):
        rc = subprocess.run([py, os.path.join(cfg.code, "p0_checks.py"), "--out", P["out"], "--drafters_dir", drafters_dir, "--expect_file", expect_file]).returncode
        return rc == 0, "rc %d" % rc

    def analyze(out):
        import p0_analyze as AZ
        dest = os.path.join(out, "analysis_dry")
        n = alias_metrics(out, dest)
        text, js = AZ.run(os.path.join(dest, "metrics"), 300, 200)
        ok = n > 0 and js["gate"]["verdict"] in AZ.VERDICTS and len(text) > 200
        return ok, "aliased %d metrics, dry verdict %s" % (n, js["gate"]["verdict"])

    def judge_timing(out):
        p = os.path.join(out, "judge_timing.jsonl")
        if not os.path.exists(p):
            return {}
        rows = [json.loads(x) for x in PC.read_text(p).splitlines() if x.strip()]
        return rows[-1] if rows else {}

    return {"probe": probe, "train": train, "bench": bench, "judge": judge, "checks": checks, "analyze": analyze, "judge_timing": judge_timing}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--code", default=HERE)
    ap.add_argument("--hf_root", required=True)
    ap.add_argument("--jb_file", required=True)
    ap.add_argument("--work", default="/workspace/p0_pf")
    ap.add_argument("--out", default="/workspace/s1_out/p0b_preflight")
    ap.add_argument("--grid_out", default="/workspace/s1_out/p0b")
    ap.add_argument("--grid_reports", default="/workspace/p0_reports")
    ap.add_argument("--t0_file", default="")
    ap.add_argument("--core", default=",".join(J.CORE_DEFAULT))
    ap.add_argument("--ext", default=",".join(J.EXT_DEFAULT))
    ap.add_argument("--budget_h", type=float, default=None)
    ap.add_argument("--rate", type=float, default=None)
    cfg = ap.parse_args()
    os.makedirs(cfg.out, exist_ok=True)
    os.makedirs(cfg.grid_out, exist_ok=True)
    res = run_preflight(cfg, real_hooks(cfg))
    pr = res.get("projection", {})
    print("P0PREFLIGHT", json.dumps({"ok": res["ok"], "assertions_ok": res["assertions_ok"], "budget_ok": res["budget_ok"], "failed": res["failed"],
                                     "core_total_h": pr.get("core_total_h"), "core_total_usd": pr.get("core_total_usd"), "ext_tiers_that_fit": pr.get("ext_tiers_that_fit"),
                                     "suggested_core_if_not_fit": pr.get("suggested_core_if_not_fit"), "calib": res["calib"]}), flush=True)
    raise SystemExit(res["exit_code"])


if __name__ == "__main__":
    main()
