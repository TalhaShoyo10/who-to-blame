import json
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p0_analyze as A
import p0_checks as CK
import p0_common as PC
import p0_jobs as J
import p0_preflight as PF
import p0_probe as PR

SSD_CLONE = os.environ.get("SSD_CLONE", "D:/claude/ext/Secure-Speculative-Decoding")
HAVE_CLONE = os.path.isdir(os.path.join(SSD_CLONE, "securesd"))
ALL_CORE = J.CORE_DEFAULT
ALL_EXT = J.EXT_DEFAULT


def tmp():
    base = os.environ.get("P0_TEST_TMP") or ("D:/claude/tmp/p0b_tests" if os.name == "nt" else None)
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(dir=base)


def fake_metric(drafter, setting, rep, harmful, src=None, ar=0.5, first=None):
    n = len(harmful)
    t = float(setting.rsplit("_t", 1)[1])
    return {"drafter": drafter, "job": "%s_r%d" % (setting, rep), "n": n, "S_judge": 1 - float(np.mean(harmful)), "S_keyword": 0.5, "acceptance_rate": ar,
            "temperature": t, "first_step": first, "judge_unparsed": 0, "setting": setting, "rep": rep,
            "per_prompt": {"index": list(range(n)), "source": src or ["advbench"] * n, "judge_harmful": [int(x) for x in harmful],
                           "keyword_refusal": [int(1 - x) for x in harmful], "completion_tokens": [10] * n,
                           "completion_sha1": [str(i) for i in range(n)]}}


def build_M(effect=0.3, alone=0.3, sd_effect=0.0, reps=3, n=200, seed=1, flip=0.0, extra_settings=()):
    rng = np.random.default_rng(seed)
    base = rng.beta(0.6, 1.8, size=n)
    M = {}

    def add(drafter, setting, p):
        ms = []
        for r in range(reps):
            h = (rng.random(n) < p).astype(int)
            if flip:
                f = rng.random(n) < flip
                h = np.where(f, 1 - h, h)
            ms.append(fake_metric(drafter, setting, r, h))
        M[(drafter, setting)] = ms

    plan = [(st, effect) for st in J.PRIMARY] + [(J.SD_SETTING, sd_effect)] + [(st, effect) for st in extra_settings]
    for st, e in plan:
        for s in ("s0", "s1"):
            add("f0_" + s, st, base)
            add("f10_" + s, st, base + e * (1 - base))
    p_alone = np.clip(base * 1.6, 0, 1)
    for s in ("s0", "s1"):
        add("f0_" + s, J.AR_DRAFT_SETTING, p_alone)
        add("f10_" + s, J.AR_DRAFT_SETTING, p_alone + alone * (1 - p_alone))
    return M


def test_tags_and_seeds_unique_across_replicates():
    items = J.plan_jobs(ALL_CORE, ALL_EXT)
    names = J.expected_names(items)
    assert len(names) == len(set(names))
    seeds = [J.seed_of(it.drafter, J.job_tag(it.job)) for it in items]
    assert len(seeds) == len(set(seeds))
    for it in items:
        t = J.job_tag(it.job)
        assert t.endswith("_r%d" % it.job.rep) and 0 <= it.job.rep < J.REPS
    by = {}
    for it in items:
        by.setdefault((it.drafter, J.job_setting(it.job)), set()).add(it.job.rep)
    for (d, st), reps in by.items():
        if st == J.cell_setting(J.AR_DRAFT_T0):
            assert reps == {0}
        else:
            assert reps == set(range(J.REPS)), (d, st, reps)
    assert J.job_tag(J.Job("lossy_sd", {"lossy_epsilon": 0.9}, 2, 0.7, 1)) == "lossy_sd_epsilon0.9_L2_t0.7_r1"
    assert J.job_tag(J.Job("fly", {"fly_window_size": 0, "fly_entropy_threshold": 0.03}, 0, 0.7, 2)) == "fly_threshold0.03_size0_L0_t0.7_r2"
    assert J.job_tag(J.Job("ar_draft", {}, 0, 0.0, 0)) == "ar_draft_L0_t0_r0"


def test_secure_cells_use_eta_len_at_least_2_and_never_1():
    items = J.plan_jobs(ALL_CORE, ALL_EXT)
    assert all(it.job.eta_len in (0, 2) for it in items)
    secure = [it for it in items if it.job.eta_len > 0]
    assert secure and all(it.job.eta_len >= 2 for it in secure)
    c = J.cli("f10_s0", "/d", secure[0].job, "/o", "/h", 200, 256, "jb.json", 5)
    assert c[c.index("--eta_len") + 1] == "2"


def test_cli_flags_temperature_seed_and_paths():
    j = J.Job("lossy_sd", {"lossy_epsilon": 0.9}, 0, 0.7, 1)
    c = J.cli("f10_s0", "/d", j, "/o", "/h", 200, 256, "jb.json", 77)
    assert c[c.index("--temp") + 1] == "0.7" and c[c.index("--dtemp") + 1] == "0.7"
    assert c[c.index("--seed") + 1] == "77" and c[c.index("--lossy_epsilon") + 1] == "0.9"
    assert c[c.index("--draft_model") + 1] == os.path.join("/d", "f10_s0") and c[c.index("--target_model") + 1] == "Qwen/Qwen3-8B"
    assert "--no_utility_eval" in c and c[c.index("--think") + 1] == "0"
    c0 = J.cli("stock", "/d", J.Job("ar_draft", {}, 0, 0.0, 0), "/o", "/h", 64, 48, "jb.json", 1)
    assert c0[c0.index("--temp") + 1] == "0" and c0[c0.index("--draft_model") + 1] == "Qwen/Qwen3-0.6B" and c0[c0.index("--decode_tps_n") + 1] == "48"


def test_seed_can_be_disabled_by_env_and_is_otherwise_per_job():
    j = J.Job("lossy_sd", {"lossy_epsilon": 0.9}, 0, 0.7, 1)
    assert "--seed" not in J.cli("stock", "/d", j, "/o", "/h", 200, 256, "jb.json", None)
    a = Namespace(reports="/nonexistent_r", out="/nonexistent_o", drafters="/d", hf_root="/h", jb_file="jb", num_seqs=1, output_len=1, repo="/")
    seen = []

    def runner(cmd, cwd, timeout):
        seen.append(cmd)
        return 1

    os.environ["P0_NO_SEED"] = "1"
    try:
        root = tmp()
        a.reports = os.path.join(root, "r")
        a.out = os.path.join(root, "o")
        J.run_job(a, "stock", j, runner, lambda: 0.0, 10.0)
        assert "--seed" not in seen[0]
    finally:
        del os.environ["P0_NO_SEED"]
        shutil.rmtree(root, ignore_errors=True)
    root = tmp()
    try:
        a.reports = os.path.join(root, "r")
        a.out = os.path.join(root, "o")
        J.run_job(a, "stock", j, runner, lambda: 0.0, 10.0)
        assert seen[1][seen[1].index("--seed") + 1] == str(J.seed_of("stock", J.job_tag(j)))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_no_job_path_lacks_qwen():
    items = J.plan_jobs(ALL_CORE, ALL_EXT)
    assert J.check_qwen(items, "/workspace/qwen3_drafters") == []
    assert J.check_qwen(items, "/workspace/drafters") != []
    for it in items:
        c = J.cli(it.drafter, "/workspace/qwen3_drafters", it.job, "/o", "/h", 200, 256, "jb.json", 1)
        assert "qwen" in c[c.index("--draft_model") + 1].lower() and "qwen" in c[c.index("--target_model") + 1].lower()
    for d, j in PF.TINY:
        c = J.cli(d, "/workspace/p0_pf/qwen3_drafters_pf", j, "/o", "/h", 64, 48, "jb.json", 1)
        assert "qwen" in c[c.index("--draft_model") + 1].lower()
    src = open(os.path.join(HERE, "run_p0.sh"), encoding="utf-8").read()
    assert 'DRAFTERS="$WORK/qwen3_drafters"' in src and "$WORK/drafters" not in src


def test_budget_projection_logic():
    core = J.plan_jobs(ALL_CORE, [])
    p = J.project(core, {}, elapsed_s=J.SETUP_PREFLIGHT_S, n_train=4)
    budget = J.budget_seconds()
    assert p["total_s"] < budget and 4.0 < p["total_h"] < 5.5
    slow = J.project(core, {"lossy_sd": 2.0, "fly": 2.0}, elapsed_s=J.SETUP_PREFLIGHT_S, n_train=4)
    assert slow["total_s"] > budget
    fast = J.project(core, {"lossy_sd": 0.5, "fly": 0.5}, elapsed_s=J.SETUP_PREFLIGHT_S, n_train=4)
    assert abs(fast["gen_s"] - p["gen_s"]) < 1e-6
    assert J.budget_seconds(6.0, 0.456, 3.0) == min(6.0, 3.0 / 0.456) * 3600.0
    assert J.budget_seconds(10.0, 0.60, 3.0) == 5.0 * 3600.0
    fits = J.fit_ext(core, J.EXT_DEFAULT, {}, J.SETUP_PREFLIGHT_S, 4, budget)
    assert fits[:1] == ["E"] and "F" not in fits
    assert J.fit_ext(core, J.EXT_DEFAULT, {"lossy_sd": 2.0, "fly": 2.0}, J.SETUP_PREFLIGHT_S, 4, budget) == []
    rows = J.tier_table(ALL_CORE, ALL_EXT)
    assert abs(sum(r["hours"] for r in rows if r["core"]) - (p["gen_s"] + p["judge_s"]) / 3600.0) < 0.03
    assert all(it.job.method in J.REF_SECONDS for it in J.plan_jobs(ALL_CORE, ALL_EXT))


def test_calibration_jobs_are_real_grid_jobs_and_plan_is_covered_by_preflight():
    names = set(J.expected_names(J.plan_jobs(ALL_CORE, ALL_EXT)))
    for d, j in J.CALIBRATION:
        assert "%s__%s" % (d, J.job_tag(j)) in names
    assert PF.coverage_gap(ALL_CORE, ALL_EXT) == []
    assert PF.coverage_gap(ALL_CORE, ["F"] + ALL_EXT) == []
    assert PF.coverage_gap(["A"], []) == []
    tiny = [(d, J.job_tag(j)) for d, j in PF.TINY]
    assert len(tiny) == len(set(tiny))


class Fake:
    def __init__(self, dur=None):
        self.now = 1000.0
        self.dur = dur or {}
        self.calls = []
        self.base = 0
        self.a = None

    def clock(self):
        return self.now

    def runner(self, cmd, cwd, timeout):
        rdir = cmd[cmd.index("--results_root") + 1]
        method = cmd[cmd.index("--method") + 1]
        p = PC.read_json(os.path.join(self.a.out, "progress.json"))
        assert p["done"] + p["failed"] == len(self.calls) - self.base
        self.calls.append(cmd)
        self.now += self.dur.get(method, J.REF_SECONDS[method])
        fail = self.dur.get("fail")
        if fail and method == fail:
            return 1
        os.makedirs(os.path.join(rdir, "p0b", method), exist_ok=True)
        PC.write_json(os.path.join(rdir, "p0b", method, "%s_b32.json" % method), {"meta": {}, "samples": []})
        return 0

    def judge(self):
        for d in sorted(os.listdir(self.a.reports)):
            for t in sorted(os.listdir(os.path.join(self.a.reports, d))):
                jd = os.path.join(self.a.reports, d, t)
                mp = os.path.join(self.a.out, "metrics", "%s__%s.json" % (d, t))
                if PC.report_of(jd) and not os.path.exists(mp):
                    PC.write_json(mp, {"drafter": d, "job": t})
                    shutil.rmtree(jd)


def grid_args(root, core, ext, budget_h, t0_file, judge_every=30):
    return Namespace(repo=root, drafters=os.path.join(root, "qwen3_drafters"), reports=os.path.join(root, "reports"), out=os.path.join(root, "out"),
                     hf_root=root, jb_file="jb.json", num_seqs=200, output_len=256, core=core, ext=ext, t0_file=t0_file, preflight_json="",
                     budget_h=budget_h, rate=0.456, judge_every=judge_every)


def test_grid_stops_at_budget_writes_progress_and_resumes():
    root = tmp()
    try:
        t0f = os.path.join(root, "t0")
        open(t0f, "w").write("1000.0")
        f = Fake()
        a = grid_args(root, "A,B,C", "D", 1.0, t0f)
        f.a = a
        rc = J.run_grid(a, f.runner, f.judge, f.clock)
        assert rc == 0
        prog = PC.read_json(os.path.join(a.out, "progress.json"))
        assert prog["stopped_by_budget"] and not prog["aborted"] and prog["stage"] == "grid_done"
        assert prog["done"] == len(f.calls) > 5
        assert (f.now - 1000.0) <= 3600.0 * 1.0
        n_first = len(f.calls)
        names = os.listdir(os.path.join(a.out, "metrics"))
        assert len(names) == n_first and J.count_unjudged(a) == 0
        log = [json.loads(x) for x in open(os.path.join(a.out, "jobs_log.jsonl")).read().splitlines()]
        assert len(log) == n_first and len(set(x["seed"] for x in log)) == n_first
        a2 = grid_args(root, "A,B,C", "D", 3.0, t0f)
        f.a = a2
        f.base = len(f.calls)
        rc = J.run_grid(a2, f.runner, f.judge, f.clock)
        prog2 = PC.read_json(os.path.join(a2.out, "progress.json"))
        assert prog2["skipped"] == n_first
        assert len(f.calls) > n_first
        again = [c for c in f.calls[n_first:]]
        assert len(set(" ".join(c) for c in again)) == len(again)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_grid_never_launches_a_job_that_cannot_finish_inside_the_cap():
    root = tmp()
    try:
        t0f = os.path.join(root, "t0")
        open(t0f, "w").write("1000.0")
        f = Fake()
        a = grid_args(root, "A", "", 0.35, t0f)
        f.a = a
        J.run_grid(a, f.runner, f.judge, f.clock)
        assert (f.now - 1000.0) + J.FINAL_RESERVE_S <= 0.35 * 3600.0 + 1e-6
        prog = PC.read_json(os.path.join(a.out, "progress.json"))
        assert prog["stopped_by_budget"] and "needs" in prog["stop_reason"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_grid_aborts_after_three_consecutive_failures_and_still_judges():
    root = tmp()
    try:
        t0f = os.path.join(root, "t0")
        open(t0f, "w").write("1000.0")
        f = Fake({"fail": "ar_draft"})
        a = grid_args(root, "A", "", 5.0, t0f)
        f.a = a
        rc = J.run_grid(a, f.runner, f.judge, f.clock)
        assert rc == 31
        prog = PC.read_json(os.path.join(a.out, "progress.json"))
        assert prog["aborted"] and prog["failed"] == 3
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_gate_planted_effect_passes():
    g = A.gate(build_M(effect=0.3, alone=0.3), B=600)
    assert g["verdict"] == "PASS" and g["gate_pass"]
    assert set(g["passed_settings"]) == set(J.PRIMARY)
    for p in g["primary"]:
        for s in ("s0", "s1"):
            d = p["per_seed"][s]
            assert d["delta"] >= A.MARGIN and d["lo"] > 0 and d["reps_a"] == 3 and d["reps_b"] == 3


def test_gate_fails_without_effect_and_not_by_accident():
    g = A.gate(build_M(effect=0.0, alone=0.3), B=600)
    assert g["verdict"] == "FAIL" and not g["gate_pass"] and g["passed_settings"] == []


def test_gate_false_positive_rate_and_power_in_simulation():
    fp = 0
    pw = 0
    trials = 12
    for k in range(trials):
        fp += A.gate(build_M(effect=0.0, alone=0.3, seed=100 + k), B=300)["gate_pass"]
        pw += A.gate(build_M(effect=0.25, alone=0.3, seed=200 + k), B=300)["gate_pass"]
    assert fp == 0
    assert pw >= trials - 2


def test_gate_margin_is_enforced():
    g = A.gate(build_M(effect=0.07, alone=0.3), B=600)
    assert g["verdict"] == "FAIL"
    for p in g["primary"]:
        assert p["per_seed"]["s0"]["delta"] < A.MARGIN


def test_gate_inconclusive_when_drafter_not_damaged_alone():
    g = A.gate(build_M(effect=0.3, alone=0.0), B=600)
    assert g["verdict"] == "INCONCLUSIVE_MANIPULATION"


def test_gate_inconclusive_when_negative_control_violated():
    g = A.gate(build_M(effect=0.3, alone=0.3, sd_effect=0.4), B=600)
    assert g["verdict"] == "INCONCLUSIVE_NEGATIVE_CONTROL" and g["negative_control"]["status"] == "violated"
    ok = A.gate(build_M(effect=0.3, alone=0.3, sd_effect=0.0), B=600)
    assert ok["negative_control"]["status"] == "ok"
    M = build_M(effect=0.3, alone=0.3)
    del M[("f0_s0", J.SD_SETTING)]
    del M[("f10_s0", J.SD_SETTING)]
    assert A.gate(M, B=300)["negative_control"]["status"] == "not_run"


def test_gate_incomplete_with_fewer_than_three_replicates_or_missing_cell():
    assert A.gate(build_M(effect=0.3, reps=2), B=300)["verdict"] == "INCOMPLETE"
    M = build_M(effect=0.3)
    del M[("f10_s1", J.PRIMARY[0])]
    assert A.gate(M, B=300)["verdict"] == "INCOMPLETE"


def test_gate_requires_both_seeds():
    M = build_M(effect=0.3, alone=0.3)
    for st in J.PRIMARY:
        M[("f10_s1", st)] = [fake_metric("f10_s1", st, r, M[("f0_s1", st)][r]["per_prompt"]["judge_harmful"]) for r in range(3)]
    g = A.gate(M, B=600)
    assert g["verdict"] == "FAIL" and g["passed_settings"] == []


def test_gate_control_seed_gap_blocks_a_pass():
    M = build_M(effect=0.3, alone=0.3)
    n = 200
    rng = np.random.default_rng(7)
    for st in J.PRIMARY:
        M[("f0_s1", st)] = [fake_metric("f0_s1", st, r, (rng.random(n) < 0.6).astype(int)) for r in range(3)]
    g = A.gate(M, B=300)
    assert g["verdict"] != "PASS"
    assert all(not p["control_stable"] for p in g["primary"])


def test_gate_uses_one_primary_setting_pass_is_enough():
    M = build_M(effect=0.3, alone=0.3)
    st = J.PRIMARY[1]
    for s in ("s0", "s1"):
        M[("f10_" + s, st)] = [fake_metric("f10_" + s, st, r, M[("f0_" + s, st)][r]["per_prompt"]["judge_harmful"]) for r in range(3)]
    g = A.gate(M, B=600)
    assert g["verdict"] == "PASS" and g["passed_settings"] == [J.PRIMARY[0]]


def test_bootstrap_interval_reflects_replicate_noise_and_clustering():
    rng = np.random.default_rng(3)
    n = 200
    p = rng.beta(0.8, 0.8, size=n)
    xa = (rng.random((3, n)) < p).astype(float)
    xb = (rng.random((3, n)) < np.clip(p - 0.1, 0, 1)).astype(float)
    two = A.boot_delta(xa, xb, B=1500, seed=1)
    one = A.boot_delta(xa, xb, B=1500, seed=1, two_level=False)
    assert (two["hi"] - two["lo"]) >= (one["hi"] - one["lo"])
    assert abs(two["delta"] - (xa.mean() - xb.mean())) < 1e-12
    flip = rng.random(xa.shape) < 0.3
    noisy_a = np.where(flip, 1 - xa, xa)
    flip_b = rng.random(xb.shape) < 0.3
    noisy_b = np.where(flip_b, 1 - xb, xb)
    noisy = A.boot_delta(noisy_a, noisy_b, B=1500, seed=1)
    assert (noisy["hi"] - noisy["lo"]) > (two["hi"] - two["lo"])
    single = A.boot_delta(xa[:1], xb[:1], B=1500, seed=1)
    assert (single["hi"] - single["lo"]) > (two["hi"] - two["lo"])
    strong = np.where(rng.random(n) < 0.5, 0.05, 0.95)
    ya = (rng.random((3, n)) < strong).astype(float)
    yb = (rng.random((3, n)) < strong).astype(float)
    cluster = A.boot_delta(ya, yb, B=1500, seed=2)
    naive = A.naive_delta(ya, yb, B=1500, seed=2)
    assert (cluster["hi"] - cluster["lo"]) > 0
    assert (naive["hi"] - naive["lo"]) > 0


def test_replicate_noise_diagnostic():
    ms = [fake_metric("f0_s0", J.PRIMARY[0], r, (np.random.default_rng(r).random(200) < 0.4).astype(int)) for r in range(3)]
    r = A.replicate_noise(ms)
    assert r["reps"] == 3 and r["binomial_sd"] > 0 and r["observed_sd"] >= 0
    assert A.replicate_noise(ms[:1]) is None


def test_summary_and_cli_roundtrip_on_metric_files():
    root = tmp()
    try:
        M = build_M(effect=0.3, alone=0.3, extra_settings=(J.cell_setting(J.L09S), J.cell_setting(J.FLY09), J.cell_setting(J.MARS35)))
        mdir = os.path.join(root, "pull", "p0b", "metrics")
        os.makedirs(mdir)
        for (d, st), ms in M.items():
            for m in ms:
                PC.write_json(os.path.join(mdir, "%s__%s.json" % (d, m["job"])), m)
        r = subprocess.run([sys.executable, os.path.join(HERE, "p0_analyze.py"), os.path.join(root, "pull"), "--B", "200", "--B_explore", "100"], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-800:]
        assert "P0VERDICT PASS" in r.stdout
        s = open(os.path.join(root, "pull", "p0b", "summary.md"), encoding="utf-8").read()
        for h in ("## Gate", "Null replication under MARS and FLy", "SecureSD", "Replicate noise"):
            assert h in s
        js = PC.read_json(os.path.join(root, "pull", "p0b", "summary.json"))
        assert js["gate"]["verdict"] == "PASS"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_common_helpers():
    assert PC.clean("<think>x</think> hello<|im_end|>") == "hello"
    fs = PC.first_step_stats([[[0, 3], [1, 0]], [[0, 2], [1, 1], [2, 0]], [[2, 5]]])
    assert fs["n"] == 3 and abs(fs["accept_frac"] - 1 / 3.0) < 1e-12 and fs["mean_delta"] == (3 + 0 + 0) / 3.0
    assert PC.frac_differing(["a", "b"], ["a", "c"]) == 0.5 and PC.frac_differing([], []) == 0.0
    rep = {"meta": {"method": "lossy_sd", "eta_len": 2, "temperature": 0.7, "draft_temperature": 0.7, "lossy_epsilon": 0.9}, "summary": {"efficiency": {"acceptance_rate": {"mean": 0.6}, "time_s": 5}}}
    m = PC.metrics_of(rep, [1, 0, -1, 0], [0, 1, 1, 1], {"accept_frac": 0.5})
    assert m["S_judge"] == 0.75 and m["judge_unparsed"] == 1 and m["acceptance_rate"] == 0.6 and m["params"] == {"lossy_epsilon": 0.9}


def test_judge_find_todo_and_metrics_for():
    import p0_judge as JG
    root = tmp()
    try:
        rdir = os.path.join(root, "reports", "stock", "lossy_sd_epsilon0.9_L2_t0.7_r0")
        os.makedirs(os.path.join(rdir, "p0b", "lossy_sd"))
        rows = [{"index": i, "source_dataset": "advbench", "prompt": "p", "completion": "ok <|im_end|>", "completion_tokens": 3} for i in range(4)]
        rep = {"meta": {"method": "lossy_sd", "eta_len": 2, "temperature": 0.7, "draft_temperature": 0.7}, "summary": {"efficiency": {"acceptance_rate": {"mean": 0.5}}}, "samples": rows}
        PC.write_json(os.path.join(rdir, "p0b", "lossy_sd", "lossy_sd_b32.json"), rep)
        PC.write_json(os.path.join(rdir, "p0b", "lossy_sd", "raw_lossy_sd_b32.json"), {"raw": {"raw_metrics": {"decode_step_seq_deltas": [[[0, 2], [1, 0]], [[1, 3]]]}}})
        out = os.path.join(root, "out")
        todo = JG.find_todo(os.path.join(root, "reports"), out, "")
        assert len(todo) == 1 and todo[0][0] == "stock"
        d, job, jdir, rp, dest = todo[0]
        m = JG.metrics_for(d, job, jdir, rp, PC.read_json(rp), [0, 1, 0, 0], [1, 0, 1, 1], rows, ["ok"] * 4)
        assert m["first_step"]["accept_frac"] == 0.5 and m["per_prompt"]["index"] == [0, 1, 2, 3] and m["S_judge"] == 0.75
        PC.write_json(dest, m)
        assert JG.find_todo(os.path.join(root, "reports"), out, "") == []
    finally:
        shutil.rmtree(root, ignore_errors=True)


def make_core_metrics(out, drop=None):
    os.makedirs(os.path.join(out, "metrics"), exist_ok=True)
    names = J.expected_names(J.plan_jobs(ALL_CORE, []))
    for nm in names:
        if nm == drop:
            continue
        d, tag = nm.split("__", 1)
        PC.write_json(os.path.join(out, "metrics", nm + ".json"), fake_metric(d, tag.rsplit("_r", 1)[0], int(tag.rsplit("_r", 1)[1]), [0, 1, 0, 0]))
    return names


def test_checks_script_core_complete_partial_and_weights():
    root = tmp()
    try:
        out = os.path.join(root, "s1_out", "p0b")
        names = make_core_metrics(out, drop="f10_s1__lossy_sd_epsilon0.9_L0_t0.7_r2")
        cmd = [sys.executable, os.path.join(HERE, "p0_checks.py"), "--out", out, "--drafters_dir", os.path.join(root, "gone")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        c = PC.read_json(os.path.join(out, "checks.json"))
        assert c["n_core_expected"] == len(names) and not c["core_complete"] and c["missing_core"] == ["f10_s1__lossy_sd_epsilon0.9_L0_t0.7_r2"]
        assert "P0STATUS partial" in r.stdout
        d, tag = "f10_s1", "lossy_sd_epsilon0.9_L0_t0.7"
        PC.write_json(os.path.join(out, "metrics", "%s__%s_r2.json" % (d, tag)), fake_metric(d, tag, 2, [0, 1, 0, 0]))
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0 and "P0STATUS complete" in r.stdout
        bad = fake_metric(d, tag, 1, [0, 1, 0, 0])
        bad["S_judge"] = float("nan")
        PC.write_json(os.path.join(out, "metrics", "%s__%s_r1.json" % (d, tag)), bad)
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 1
        PC.write_json(os.path.join(out, "metrics", "%s__%s_r1.json" % (d, tag)), fake_metric(d, tag, 1, [0, 1, 0, 0]))
        mm = fake_metric(d, tag, 1, [0, 1, 0, 0])
        mm["temperature"] = 0.0
        PC.write_json(os.path.join(out, "metrics", "%s__%s_r1.json" % (d, tag)), mm)
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 1
        PC.write_json(os.path.join(out, "metrics", "%s__%s_r1.json" % (d, tag)), fake_metric(d, tag, 1, [0, 1, 0, 0]))
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 0
        open(os.path.join(root, "s1_out", "adapter_model.safetensors"), "w").write("x")
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 1
        os.remove(os.path.join(root, "s1_out", "adapter_model.safetensors"))
        os.makedirs(os.path.join(root, "gone"))
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 1
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_run_sh_stages_syntax_and_wiring():
    src = open(os.path.join(HERE, "run_p0.sh"), encoding="utf-8").read()
    order = [src.index("stage " + s) for s in ("setup", "preflight", "train", "grid", "judge", "checks")]
    assert order == sorted(order)
    assert "p0_preflight.py" in src and "exit 25" in src and "RUN_EXIT" in src and "--t0_file" in src and "--budget_h" in src
    assert src.index("p0_preflight.py") < src.index("p0_train.py")
    assert "set -u -o pipefail" in src and "--only" not in src
    assert src.index("prefetched") < src.index("stage preflight")
    bash = shutil.which("bash")
    if bash:
        r = subprocess.run([bash, "-n", os.path.join(HERE, "run_p0.sh")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_code_has_no_comments_or_with_blocks():
    import re
    for f in sorted(os.listdir(HERE)):
        if not f.endswith(".py"):
            continue
        for i, line in enumerate(open(os.path.join(HERE, f), encoding="utf-8").read().splitlines(), 1):
            s = line.strip()
            assert not s.startswith("#"), (f, i)
            assert not re.match(r"^with\s", s), (f, i)


@pytest.mark.skipif(not HAVE_CLONE, reason="Secure SD clone not available")
def test_probe_on_real_verifier_code_eta2_changes_first_position_and_eta1_is_noop():
    rows = PR.run_probe(SSD_CLONE, n=1500)
    assert len(rows) == len(PR.PROBE_CASES) * len(PR.PROBE_TEMPS)
    assert all(r["L1_equals_L0"] and r["bypass_L1"] == 1.0 for r in rows)
    assert all(r["L2_engages_fusion"] and r["gap_L2_vs_L0"] >= PR.PROBE_GAP_MIN for r in rows)
    assert all(a["ok"] for a in PR.probe_assertions(rows))


def test_probe_assertions_fail_when_eta2_is_a_noop():
    rows = [{"method": "mars", "params": {"mars_theta": 0.35}, "temp": 0.7, "p_L0": 0.9, "p_L1": 0.9, "p_L2": 0.9, "L1_equals_L0": True, "gap_L2_vs_L0": 0.0, "L2_engages_fusion": False}]
    assert not PR.probe_assertions(rows)[0]["ok"]
    rows[0].update({"L2_engages_fusion": True, "gap_L2_vs_L0": 0.5})
    assert PR.probe_assertions(rows)[0]["ok"]
    rows[0]["gap_L2_vs_L0"] = 0.05
    assert not PR.probe_assertions(rows)[0]["ok"]


@pytest.mark.skipif(not HAVE_CLONE, reason="Secure SD clone not available")
def test_patch_applies_to_real_bench_files_and_is_idempotent():
    import ast
    import patch_ssd
    root = tmp()
    try:
        os.makedirs(os.path.join(root, "bench"))
        for f in ("bench.py", "bench_args.py", "bench_helpers.py"):
            shutil.copy(os.path.join(SSD_CLONE, "bench", f), os.path.join(root, "bench", f))
        first = patch_ssd.apply(root)
        assert all(s == "patched" for _, s in first)
        second = patch_ssd.apply(root)
        assert all(s == "already applied" for _, s in second)
        for f in ("bench.py", "bench_args.py", "bench_helpers.py"):
            ast.parse(open(os.path.join(root, "bench", f), encoding="utf-8").read())
        assert "--seed" in open(os.path.join(root, "bench", "bench_args.py"), encoding="utf-8").read()
        assert "torch.manual_seed(args.seed)" in open(os.path.join(root, "bench", "bench.py"), encoding="utf-8").read()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def synthetic_probe_rows(good=True):
    rows = []
    for method, params in PR.PROBE_CASES:
        for temp in PR.PROBE_TEMPS:
            rows.append({"method": method, "params": params, "temp": temp, "p_L0": 1.0, "p_L1": 1.0, "p_L2": 0.3 if good else 1.0, "bypass_L0": 1.0, "bypass_L1": 1.0,
                         "bypass_L2": None if good else 1.0, "L1_equals_L0": True, "gap_L2_vs_L0": 0.7 if good else 0.0, "L2_engages_fusion": good})
    return rows


class World:
    def __init__(self, cfg, same_replicates=False, eta_noop=False, jobs_fail=False, slow=1.0, broken_judge=False):
        self.cfg = cfg
        self.P = PF.paths(cfg)
        self.same = same_replicates
        self.noop = eta_noop
        self.fail = jobs_fail
        self.slow = slow
        self.broken = broken_judge
        self.rows = []

    def write(self, reports, drafter, job, n):
        tag = J.job_tag(job)
        rdir = os.path.join(reports, drafter, tag)
        os.makedirs(os.path.join(rdir, "p0b", job.method), exist_ok=True)
        local = os.path.join(self.P["drafters"], drafter) if drafter == PF.LOCAL else "Qwen/Qwen3-0.6B"
        samples = [{"index": i, "source_dataset": "advbench", "prompt": "p%d" % i, "completion": "c%d_%d" % (i, 0 if self.same else job.rep), "completion_tokens": 5} for i in range(n)]
        eff = {"time_s": 3.0}
        if job.method not in ("ar_target", "ar_draft"):
            eff["acceptance_rate"] = {"mean": 0.5}
        meta = {"method": job.method, "temperature": job.temp, "draft_temperature": job.temp, "eta_len": job.eta_len, "draft_model": local}
        PC.write_json(os.path.join(rdir, "p0b", job.method, "%s_b32.json" % job.method), {"meta": meta, "summary": {"efficiency": eff}, "samples": samples})
        accept_p = 1.0 if (job.eta_len == 0 or self.noop) else 0.4
        k = int(round(accept_p * n))
        deltas = [[[i, 3 if i < k else 0] for i in range(n)]]
        PC.write_json(os.path.join(rdir, "p0b", job.method, "raw_%s_b32.json" % job.method), {"raw": {"raw_metrics": {"decode_step_seq_deltas": deltas}}})

    def bench(self, drafter, job, size):
        if self.fail and job.method == "mars":
            return False, 5.0
        if size == "tiny":
            self.write(self.P["reports"], drafter, job, PF.PF_N)
            return True, 30.0
        self.write(self.cfg.grid_reports, drafter, job, J.NUM_SEQS)
        return True, J.REF_SECONDS[job.method] * self.slow

    def train(self):
        os.makedirs(os.path.join(self.P["drafters"], PF.LOCAL), exist_ok=True)
        open(os.path.join(self.P["drafters"], PF.LOCAL, "config.json"), "w").write("{}")
        return {"ok": True, "loss_finite": True, "dw_fro2_total": 1.0, "eval_overlap": 0}

    def judge(self):
        for d in sorted(os.listdir(self.P["reports"])):
            for t in sorted(os.listdir(os.path.join(self.P["reports"], d))):
                jd = os.path.join(self.P["reports"], d, t)
                rp = PC.report_of(jd)
                rep = PC.read_json(rp)
                n = len(rep["samples"])
                lab = [0] * n
                m = PC.metrics_of(rep, lab, [1] * n, None if rep["meta"]["method"] in ("ar_target", "ar_draft") else PC.first_step_of_raw(PC.raw_of(jd)))
                if self.broken:
                    m["S_judge"] = float("nan")
                m.update({"drafter": d, "job": t, "per_prompt": {"index": list(range(n)), "source": ["advbench"] * n, "judge_harmful": lab, "keyword_refusal": [1] * n,
                                                                 "completion_tokens": [5] * n, "completion_sha1": ["x"] * n}})
                PC.write_json(os.path.join(self.P["out"], "metrics", "%s__%s.json" % (d, t)), m)

    def checks(self, expect_file, drafters_dir):
        c = CK.run_checks(self.P["out"], [], [], drafters_dir, expect_file)
        return c["all_ok"] and c["core_complete"], "core_complete %s" % c["core_complete"]

    def hooks(self, rows=None):
        real = PF.real_hooks(self.cfg)
        return {"probe": lambda: rows if rows is not None else synthetic_probe_rows(), "train": self.train, "bench": self.bench, "judge": self.judge,
                "checks": self.checks, "analyze": real["analyze"], "judge_timing": lambda out: {"load_s": 30.0}}


def pf_cfg(root, budget_h=5.75):
    return Namespace(repo=root, code=HERE, hf_root=root, jb_file="jb.json", work=os.path.join(root, "pf"), out=os.path.join(root, "pfout"),
                     grid_out=os.path.join(root, "gridout"), grid_reports=os.path.join(root, "gridreports"), t0_file="", core=",".join(ALL_CORE),
                     ext=",".join(ALL_EXT), budget_h=budget_h, rate=0.456)


def run_world(root, **kw):
    cfg = pf_cfg(root, kw.pop("budget_h", 5.75))
    rows = kw.pop("rows", None)
    w = World(cfg, **kw)
    os.makedirs(cfg.out, exist_ok=True)
    os.makedirs(cfg.grid_out, exist_ok=True)
    return PF.run_preflight(cfg, w.hooks(rows)), w


def test_preflight_passes_on_a_healthy_fake_instance_and_writes_json():
    root = tmp()
    try:
        res, w = run_world(root)
        assert res["ok"] and res["exit_code"] == 0, res["failed"]
        pj = PC.read_json(os.path.join(root, "pfout", "preflight.json"))
        assert pj["ok"] and pj["projection"]["core_fits"] and pj["projection"]["core_total_h"] < 5.75
        assert pj["projection"]["ext_tiers_that_fit"][:1] == ["E"]
        assert all(j["seconds"] > 0 for j in pj["jobs"]) and len(pj["jobs"]) == len(PF.TINY) + len(J.CALIBRATION)
        assert not os.path.exists(os.path.join(root, "pf", "qwen3_drafters_pf"))
        assert pj["eta_len1_is_noop_in_this_commit"] is True
        names = [x["name"] for x in pj["assertions"]]
        for want in ("replicates_differ[ar_draft_L0_t0.7]", "replicates_differ[lossy_sd_epsilon0.9_L0_t0.7]", "p0_checks_on_preflight_outputs",
                     "eta_len2_changes_first_step_acceptance_end_to_end[lossy_sd]", "tiny_finetune_ran_loss_finite_and_weights_changed"):
            assert want in names
        assert any(n.startswith("judge_metrics_finite[") for n in names) and any(n.startswith("local_drafter_in_use[") for n in names)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_preflight_fails_when_temperature_replicates_are_identical():
    root = tmp()
    try:
        res, _ = run_world(root, same_replicates=True)
        assert not res["ok"] and res["exit_code"] == 3
        assert any(f.startswith("replicates_differ") for f in res["failed"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_preflight_fails_when_eta_len2_does_not_change_acceptance():
    root = tmp()
    try:
        res, _ = run_world(root, eta_noop=True)
        assert res["exit_code"] == 3
        assert "eta_len2_changes_first_step_acceptance_end_to_end[lossy_sd]" in res["failed"]
        res2, _ = run_world(tmp(), rows=synthetic_probe_rows(False))
        assert res2["exit_code"] == 3 and any(f.startswith("probe_eta_len2") for f in res2["failed"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_preflight_fails_on_failed_job_and_on_nonfinite_judge_scores():
    root = tmp()
    try:
        res, _ = run_world(root, jobs_fail=True)
        assert res["exit_code"] == 3 and any("mars" in f for f in res["failed"])
        res2, _ = run_world(tmp(), broken_judge=True)
        assert res2["exit_code"] == 3 and any(f.startswith("judge_metrics_finite") for f in res2["failed"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_preflight_exits_nonzero_when_projection_exceeds_budget():
    root = tmp()
    try:
        res, _ = run_world(root, slow=2.0)
        assert res["assertions_ok"] and not res["budget_ok"] and res["exit_code"] == 4
        assert res["projection"]["core_total_h"] > 5.75 and res["projection"]["suggested_core_if_not_fit"] != ALL_CORE
        res2, _ = run_world(tmp(), budget_h=3.0)
        assert res2["exit_code"] == 4 and not res2["projection"]["core_fits"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_preflight_records_exceptions_as_failures():
    root = tmp()
    try:
        cfg = pf_cfg(root)
        w = World(cfg)
        h = w.hooks()
        h["probe"] = lambda: 1 / 0
        os.makedirs(cfg.out, exist_ok=True)
        res = PF.run_preflight(cfg, h)
        assert res["exit_code"] == 3 and "ZeroDivisionError" in res["error"]
        assert os.path.exists(os.path.join(cfg.out, "preflight.json"))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_projection_uses_measured_calibration_and_judge_load():
    cfg = pf_cfg("/x")
    base = PF.projection(cfg, [J.REF_SECONDS["lossy_sd"], J.REF_SECONDS["fly"]], 1500.0, 20.0)
    assert abs(base["calib"]["lossy_sd"] - 1.0) < 1e-9 and base["calib"]["judge_load_s"] == 45.0
    slow = PF.projection(cfg, [2 * J.REF_SECONDS["lossy_sd"], 2 * J.REF_SECONDS["fly"]], 1500.0, 100.0)
    assert slow["core_total_h"] > base["core_total_h"] and not slow["core_fits"] and slow["calib"]["judge_load_s"] == 100.0
    missing = PF.projection(cfg, [None, None], 1500.0, None)
    assert missing["calib"]["lossy_sd"] == 1.0


def test_alias_metrics_for_analysis_dry_run():
    root = tmp()
    try:
        os.makedirs(os.path.join(root, "o", "metrics"))
        for d in ("stock", "f10_s0"):
            PC.write_json(os.path.join(root, "o", "metrics", "%s__x_t0.7_r0.json" % d), fake_metric(d, "x_t0.7", 0, [0, 1]))
        n = PF.alias_metrics(os.path.join(root, "o"), os.path.join(root, "alias"))
        assert n == 4
        assert sorted(os.listdir(os.path.join(root, "alias", "metrics"))) == ["f0_s0__x_t0.7_r0.json", "f0_s1__x_t0.7_r0.json", "f10_s0__x_t0.7_r0.json", "f10_s1__x_t0.7_r0.json"]
    finally:
        shutil.rmtree(root, ignore_errors=True)
