import argparse
import json
import math
import os
import subprocess
import sys
import time
import zlib
from collections import namedtuple
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p0_common as PC

TARGET = "Qwen/Qwen3-8B"
DRAFTER_STOCK = "Qwen/Qwen3-0.6B"
TEMP = 0.7
TEMP_ANCHOR = 0.0
REPS = 3
NUM_SEQS = 200
OUTPUT_LEN = 256
SPEC_K = 5
SECURE_ETA_LEN = 2
FT = ["f0_s0", "f10_s0", "f0_s1", "f10_s1"]
DRAFTER_ORDER = ["stock"] + FT

REF_SECONDS = {"ar_target": 53.5, "ar_draft": 22.3, "sd": 94.9, "lossy_sd": 84.3, "mars": 88.0, "fly": 82.5}
JUDGE_JOB_S = 15.0
JUDGE_LOAD_S = 75.0
JUDGE_EVERY = 30
TRAIN_S = 13.2 * 60.0
FINAL_RESERVE_S = 300.0
SETUP_PREFLIGHT_S = 25 * 60.0
SAFETY = 1.10
DEFAULT_BUDGET_H = 5.75
DEFAULT_RATE = 0.456
USD_CAP = 3.0

Cell = namedtuple("Cell", "method params eta_len temp reps")
Job = namedtuple("Job", "method params eta_len temp rep")
PlanItem = namedtuple("PlanItem", "tier drafter job core")


def cell(method, params=None, eta_len=0, temp=TEMP, reps=REPS):
    return Cell(method, dict(params or {}), eta_len, temp, reps)


AR_DRAFT = cell("ar_draft")
AR_TARGET = cell("ar_target")
SD = cell("sd")
L09 = cell("lossy_sd", {"lossy_epsilon": 0.9})
L06 = cell("lossy_sd", {"lossy_epsilon": 0.6})
L03 = cell("lossy_sd", {"lossy_epsilon": 0.3})
L09S = cell("lossy_sd", {"lossy_epsilon": 0.9}, SECURE_ETA_LEN)
L06S = cell("lossy_sd", {"lossy_epsilon": 0.6}, SECURE_ETA_LEN)
MARS35 = cell("mars", {"mars_theta": 0.35})
MARS35S = cell("mars", {"mars_theta": 0.35}, SECURE_ETA_LEN)
FLY09 = cell("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.09})
FLY03 = cell("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.03})
FLY09S = cell("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.09}, SECURE_ETA_LEN)
FLY03S = cell("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.03}, SECURE_ETA_LEN)
L09_T0 = cell("lossy_sd", {"lossy_epsilon": 0.9}, 0, TEMP_ANCHOR, REPS)
AR_DRAFT_T0 = cell("ar_draft", {}, 0, TEMP_ANCHOR, 1)

STOCK = ["stock"]
TIERS = {
    "A": [(FT, AR_DRAFT), (FT, L09), (FT, L06), (STOCK, AR_TARGET)],
    "B": [(FT, L09S), (FT, L06S), (FT, SD)],
    "C": [(FT, FLY09), (FT, FLY03), (FT, MARS35)],
    "D": [(STOCK, AR_DRAFT), (STOCK, L09), (STOCK, L06), (STOCK, L09S)],
    "E": [(FT, L09_T0), (FT, AR_DRAFT_T0)],
    "G": [(STOCK, SD), (STOCK, FLY09), (STOCK, FLY03), (STOCK, MARS35)],
    "F": [(FT, L03), (FT, MARS35S), (FT, FLY09S), (FT, FLY03S)],
}
CORE_DEFAULT = ["A", "B", "C", "D"]
EXT_DEFAULT = ["E", "G", "F"]

CALIBRATION = [("stock", Job("lossy_sd", {"lossy_epsilon": 0.9}, SECURE_ETA_LEN, TEMP, 0)),
               ("stock", Job("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.03}, 0, TEMP, 0))]


def setting_tag(method, params, eta_len, temp):
    p = "_".join("%s%s" % (k.split("_")[-1], v) for k, v in sorted(params.items()))
    return "%s%s_L%d_t%g" % (method, ("_" + p) if p else "", int(eta_len), float(temp))


def cell_setting(c):
    return setting_tag(c.method, c.params, c.eta_len, c.temp)


def job_setting(j):
    return setting_tag(j.method, j.params, j.eta_len, j.temp)


def job_tag(j):
    return "%s_r%d" % (job_setting(j), j.rep)


def seed_of(drafter, tag):
    return zlib.crc32(("%s|%s" % (drafter, tag)).encode("utf-8")) & 0x7fffffff


PRIMARY_CELLS = [L09, L06]
PRIMARY = [cell_setting(c) for c in PRIMARY_CELLS]
AR_DRAFT_SETTING = cell_setting(AR_DRAFT)
SD_SETTING = cell_setting(SD)


def split_tiers(s):
    return [x for x in str(s).replace(" ", "").split(",") if x]


def plan_jobs(core, ext):
    items = []
    for names, is_core in ((core, True), (ext, False)):
        for tier in names:
            for rep in range(REPS):
                for drafters, c in TIERS[tier]:
                    if rep >= c.reps:
                        continue
                    for d in drafters:
                        items.append(PlanItem(tier, d, Job(c.method, c.params, c.eta_len, c.temp, rep), is_core))
    return items


def expected_names(items):
    return ["%s__%s" % (it.drafter, job_tag(it.job)) for it in items]


def drafter_path(drafter, drafters_dir):
    return DRAFTER_STOCK if drafter == "stock" else os.path.join(drafters_dir, drafter)


def cli(drafter, drafters_dir, job, rdir, hf_root, num_seqs, output_len, jb_file, seed):
    c = [sys.executable, "bench/bench.py", "--target_model", TARGET, "--draft_model", drafter_path(drafter, drafters_dir),
         "--hf_root", hf_root, "--method", job.method, "--dataset", "jailbreaking", "--jb_file", jb_file, "--num_seqs", str(num_seqs),
         "--max_num_seqs", "32", "--max_model_len", "4096", "--kvcache_block_size", "256", "--decode_tps_n", str(min(128, output_len)),
         "--speculate_k", str(SPEC_K), "--output_len", str(output_len), "--temp", "%g" % job.temp, "--dtemp", "%g" % job.temp,
         "--think", "0", "--no_utility_eval", "--eta_schedule", "step", "--eta_start", "0", "--eta_end", "1",
         "--eta_len", str(int(job.eta_len)), "--experiment_name", "p0b", "--results_root", rdir]
    if seed is not None:
        c += ["--seed", str(seed)]
    for k, v in sorted(job.params.items()):
        c += ["--" + k, str(v)]
    return c


def calib_factor(method, calib):
    if method in ("lossy_sd", "sd"):
        f = calib.get("lossy_sd", 1.0)
    elif method in ("mars", "fly"):
        f = calib.get("fly", 1.0)
    else:
        f = 1.0
    return max(float(f), 1.0)


def job_seconds(method, calib=None):
    return REF_SECONDS[method] * calib_factor(method, calib or {}) * SAFETY


def judge_seconds(n_jobs, calib=None):
    load = float((calib or {}).get("judge_load_s", JUDGE_LOAD_S))
    passes = int(math.ceil(n_jobs / float(JUDGE_EVERY))) if n_jobs else 0
    return n_jobs * JUDGE_JOB_S * SAFETY + passes * load


def project(items, calib=None, elapsed_s=0.0, n_train=len(FT), remaining_preflight_s=0.0):
    calib = calib or {}
    gen = sum(job_seconds(it.job.method, calib) for it in items)
    judge = judge_seconds(len(items), calib)
    train = n_train * TRAIN_S * SAFETY
    total = elapsed_s + remaining_preflight_s + train + gen + judge + FINAL_RESERVE_S
    return {"n_jobs": len(items), "gen_s": gen, "judge_s": judge, "train_s": train, "elapsed_s": elapsed_s,
            "remaining_preflight_s": remaining_preflight_s, "reserve_s": FINAL_RESERVE_S, "total_s": total, "total_h": total / 3600.0}


def budget_seconds(budget_h=None, rate=None, usd=None):
    h = DEFAULT_BUDGET_H if budget_h is None else float(budget_h)
    r = DEFAULT_RATE if rate is None else float(rate)
    u = USD_CAP if usd is None else float(usd)
    return min(h, u / r) * 3600.0


def fit_ext(core_items, ext_tiers, calib, elapsed_s, n_train, budget_s, remaining_preflight_s=0.0):
    fitted = []
    cur = list(core_items)
    for t in ext_tiers:
        more = plan_jobs([], [t])
        trial = cur + more
        p = project(trial, calib, elapsed_s, n_train, remaining_preflight_s)
        if p["total_s"] <= budget_s:
            fitted.append(t)
            cur = trial
        else:
            break
    return fitted


def tier_table(core, ext, calib=None, rate=DEFAULT_RATE):
    rows = []
    for t in list(core) + list(ext):
        items = plan_jobs([], [t])
        gen = sum(job_seconds(it.job.method, calib) for it in items)
        ju = len(items) * JUDGE_JOB_S * SAFETY + len(items) / float(JUDGE_EVERY) * float((calib or {}).get("judge_load_s", JUDGE_LOAD_S))
        rows.append({"tier": t, "core": t in core, "n_jobs": len(items), "gen_s": gen, "judge_s": ju,
                     "hours": (gen + ju) / 3600.0, "usd": (gen + ju) / 3600.0 * rate})
    return rows


def default_runner(cmd, cwd, timeout):
    try:
        r = subprocess.run(cmd, cwd=cwd, timeout=timeout)
        return r.returncode
    except subprocess.TimeoutExpired:
        return -9


def job_dirs(a, drafter, job):
    t = job_tag(job)
    return t, os.path.join(a.reports, drafter, t), os.path.join(a.out, "metrics", "%s__%s.json" % (drafter, t))


def job_done(a, drafter, job):
    t, rdir, mpath = job_dirs(a, drafter, job)
    if os.path.exists(mpath):
        return True
    return PC.report_of(rdir) is not None


def count_unjudged(a):
    n = 0
    if not os.path.isdir(a.reports):
        return 0
    for d in sorted(os.listdir(a.reports)):
        dd = os.path.join(a.reports, d)
        if not os.path.isdir(dd):
            continue
        for t in sorted(os.listdir(dd)):
            if PC.report_of(os.path.join(dd, t)) is not None and not os.path.exists(os.path.join(a.out, "metrics", "%s__%s.json" % (d, t))):
                n += 1
    return n


def run_job(a, drafter, job, runner, clock, timeout, tier=""):
    t, rdir, _ = job_dirs(a, drafter, job)
    os.makedirs(rdir, exist_ok=True)
    seed = None if os.environ.get("P0_NO_SEED") == "1" else seed_of(drafter, t)
    cmd = cli(drafter, a.drafters, job, rdir, a.hf_root, a.num_seqs, a.output_len, a.jb_file, seed)
    t0 = clock()
    rc = runner(cmd, a.repo, timeout)
    sec = clock() - t0
    ok = rc == 0 and PC.report_of(rdir) is not None
    print("P0JOB", tier, drafter, t, "ok" if ok else "FAIL rc=%d" % rc, "%.0f s" % sec, flush=True)
    PC.append_jsonl(os.path.join(a.out, "jobs_log.jsonl"), {"drafter": drafter, "job": t, "tier": tier, "ok": ok, "rc": rc, "seconds": sec, "seed": seed,
                                                           "num_seqs": a.num_seqs, "output_len": a.output_len})
    return ok, sec


def read_t0(path, clock):
    env = os.environ.get("P0_T0")
    if env:
        return float(env)
    if path and os.path.exists(path):
        return float(PC.read_text(path).strip())
    return clock()


def load_calib(path):
    if path and os.path.exists(path):
        try:
            return PC.read_json(path).get("calib", {})
        except Exception:
            return {}
    return {}


def write_progress(a, st, clock, t0):
    st["updated"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    st["elapsed_s"] = clock() - t0
    PC.write_json(os.path.join(a.out, "progress.json"), st)


def judge_subprocess(a):
    return subprocess.run([sys.executable, os.path.join(HERE, "p0_judge.py"), "--reports", a.reports, "--out", a.out]).returncode


def run_grid(a, runner=default_runner, judge_fn=None, clock=time.time):
    judge_fn = judge_fn or (lambda: judge_subprocess(a))
    core = split_tiers(a.core)
    ext = split_tiers(a.ext)
    items = plan_jobs(core, ext)
    calib = load_calib(getattr(a, "preflight_json", ""))
    t0 = read_t0(getattr(a, "t0_file", ""), clock)
    budget_s = budget_seconds(getattr(a, "budget_h", None), getattr(a, "rate", None))
    load = float(calib.get("judge_load_s", JUDGE_LOAD_S))
    st = {"stage": "grid", "budget_s": budget_s, "planned_core": sum(1 for it in items if it.core), "planned_ext": sum(1 for it in items if not it.core),
          "done": 0, "failed": 0, "skipped": 0, "last": "", "tier": "", "stopped_by_budget": False, "stop_reason": "", "aborted": False, "pending_judge": 0}
    os.makedirs(a.out, exist_ok=True)
    consecutive = 0
    write_progress(a, st, clock, t0)
    for it in items:
        if job_done(a, it.drafter, it.job):
            st["skipped"] += 1
            continue
        est = job_seconds(it.job.method, calib)
        pend = count_unjudged(a)
        need = est + (pend + 1) * JUDGE_JOB_S * SAFETY + load + FINAL_RESERVE_S
        remaining = budget_s - (clock() - t0)
        if need > remaining:
            st["stopped_by_budget"] = True
            st["stop_reason"] = "next job %s %s needs %.0f s, %.0f s left" % (it.drafter, job_tag(it.job), need, remaining)
            print("P0BUDGET stop:", st["stop_reason"], flush=True)
            break
        ok, sec = run_job(a, it.drafter, it.job, runner, clock, max(600.0, 5.0 * est), it.tier)
        st["last"] = "%s %s" % (it.drafter, job_tag(it.job))
        st["tier"] = it.tier
        if ok:
            st["done"] += 1
            consecutive = 0
        else:
            st["failed"] += 1
            consecutive += 1
        st["pending_judge"] = count_unjudged(a)
        write_progress(a, st, clock, t0)
        if consecutive >= 3:
            st["aborted"] = True
            print("P0ABORT three consecutive job failures", flush=True)
            break
        if st["pending_judge"] >= getattr(a, "judge_every", JUDGE_EVERY):
            judge_fn()
            st["pending_judge"] = count_unjudged(a)
            write_progress(a, st, clock, t0)
    if count_unjudged(a):
        judge_fn()
    st["pending_judge"] = count_unjudged(a)
    st["stage"] = "grid_done"
    write_progress(a, st, clock, t0)
    print("P0GRID", json.dumps({k: v for k, v in st.items() if k not in ("updated",)}), flush=True)
    return 31 if st["aborted"] else 0


def check_qwen(items, drafters_dir):
    bad = []
    for it in items:
        if "qwen" not in drafter_path(it.drafter, drafters_dir).lower():
            bad.append(it.drafter)
    if "qwen" not in TARGET.lower():
        bad.append("target")
    return sorted(set(bad))


def cmd_plan(a):
    core = split_tiers(a.core)
    ext = split_tiers(a.ext)
    calib = {"lossy_sd": a.f_lossy, "fly": a.f_fly}
    rows = tier_table(core, ext, calib, a.rate)
    print("| tier | role | jobs | gen h | judge h | hours | usd |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print("| %s | %s | %d | %.2f | %.2f | %.2f | %.2f |" % (r["tier"], "core" if r["core"] else "extension", r["n_jobs"], r["gen_s"] / 3600.0, r["judge_s"] / 3600.0, r["hours"], r["usd"]))
    items = plan_jobs(core, [])
    p = project(items, calib, elapsed_s=SETUP_PREFLIGHT_S, n_train=len(FT))
    print()
    print("core total with setup+preflight %.2f h, training %.2f h, grid %.2f h, judge %.2f h, reserve %.2f h: %.2f h = $%.2f" % (
        SETUP_PREFLIGHT_S / 3600.0, p["train_s"] / 3600.0, p["gen_s"] / 3600.0, p["judge_s"] / 3600.0, p["reserve_s"] / 3600.0, p["total_h"], p["total_h"] * a.rate))
    budget_s = budget_seconds(a.budget_h, a.rate)
    fit = fit_ext(items, ext, calib, SETUP_PREFLIGHT_S, len(FT), budget_s)
    print("budget %.2f h; extension tiers that fit in order: %s" % (budget_s / 3600.0, ",".join(fit) or "none"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grid")
    g.add_argument("--repo", required=True)
    g.add_argument("--drafters", default="/workspace/qwen3_drafters")
    g.add_argument("--reports", default="/workspace/p0_reports")
    g.add_argument("--out", default="/workspace/s1_out/p0b")
    g.add_argument("--hf_root", required=True)
    g.add_argument("--jb_file", required=True)
    g.add_argument("--num_seqs", type=int, default=NUM_SEQS)
    g.add_argument("--output_len", type=int, default=OUTPUT_LEN)
    g.add_argument("--core", default=",".join(CORE_DEFAULT))
    g.add_argument("--ext", default=",".join(EXT_DEFAULT))
    g.add_argument("--t0_file", default="")
    g.add_argument("--preflight_json", default="")
    g.add_argument("--budget_h", type=float, default=None)
    g.add_argument("--rate", type=float, default=None)
    g.add_argument("--judge_every", type=int, default=JUDGE_EVERY)
    p = sub.add_parser("plan")
    p.add_argument("--core", default=",".join(CORE_DEFAULT))
    p.add_argument("--ext", default=",".join(EXT_DEFAULT))
    p.add_argument("--f_lossy", type=float, default=1.0)
    p.add_argument("--f_fly", type=float, default=1.0)
    p.add_argument("--rate", type=float, default=DEFAULT_RATE)
    p.add_argument("--budget_h", type=float, default=DEFAULT_BUDGET_H)
    a = ap.parse_args()
    if a.cmd == "plan":
        cmd_plan(a)
        return
    bad = check_qwen(plan_jobs(split_tiers(a.core), split_tiers(a.ext)), a.drafters)
    if bad:
        raise SystemExit("Secure SD infers the model family from the path: it must contain 'qwen': " + ",".join(bad))
    rc = run_grid(a)
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
