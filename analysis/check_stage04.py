import csv
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("S04_OUT") or os.path.join(HERE, "..", "results")
RUNS = [
    ("Qwen3-8B", 0, "qwen3-8b_seed0_pull", "qwen3-8b"),
    ("Qwen3-8B", 1, "qwen3-8b_seed1_pull", "qwen3-8b"),
    ("Llama-3.1-8B", 0, "llama3.1-8b-it_seed0_pull", "llama3.1-8b-it"),
    ("Llama-3.1-8B", 1, "llama3.1-8b-it_seed1_pull", "llama3.1-8b-it"),
]
EXTRA = [
    {"tag": "Qwen3-8B s0 30% harmful", "pull": "qwen30_sweeps_pull", "run": "qwen3-8b_seed0_h30", "quick": "qwen3-8b_seed0_h30_quick", "stress": "qwen3-8b_stress", "kind": "full", "harm": 0.3},
    {"tag": "Gemma-2-9B-it s0", "pull": "gemma2-9b-it_seed0_pull", "run": "gemma2-9b-it_seed0", "quick": "gemma2-9b-it_seed0_quick", "stress": "gemma2-9b-it_stress", "kind": "full", "harm": 0.1},
    {"tag": "Qwen3-8B sweep", "pull": "qwen30_sweeps_pull", "run": "qwen3-8b_sweep", "quick": None, "stress": None, "kind": "sweep", "harm": None},
    {"tag": "Llama-3.1-8B sweep", "pull": "qwen30_sweeps_pull", "run": "llama3.1-8b-it_sweep", "quick": None, "stress": None, "kind": "sweep", "harm": None},
]
SWEEP_SOURCES = [
    ("Qwen3-8B (sweep mode)", "Qwen3-8B sweep"),
    ("Qwen3-8B (inside the 30% run)", "Qwen3-8B s0 30% harmful"),
    ("Llama-3.1-8B (sweep mode)", "Llama-3.1-8B sweep"),
    ("Gemma-2-9B-it (inside its run)", "Gemma-2-9B-it s0"),
]
NEED = ["summary.md", "hypotheses.csv", "evals.csv", "timing.json", "checks.json"]
NEED_SWEEP = ["summary.md", "sweep.json", "timing.json", "checks.json"]
WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt")
GATE = ["H1.1 ablation", "H1.1 steering", "H2.3", "H2.4"]
NOTES = "stage04_notes.md"


def read_json(p):
    f = open(p, encoding="utf-8")
    d = json.load(f)
    f.close()
    return d


def read_text(p):
    f = open(p, encoding="utf-8")
    s = f.read()
    f.close()
    return s


def read_hyp(p):
    f = open(p, encoding="utf-8")
    rows = {r["hypothesis"]: r for r in csv.DictReader(f)}
    f.close()
    return rows


def weight_scan(root):
    hits = []
    for d, dirs, files in os.walk(root):
        for x in dirs:
            if x.startswith("adapter"):
                hits.append(os.path.join(d, x))
        for x in files:
            if x.lower().endswith(WEIGHT_EXT) or x.startswith("adapter"):
                hits.append(os.path.join(d, x))
    return hits


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x, nd=3):
    if x is None:
        return "NA"
    if isinstance(x, float):
        return ("%." + str(nd) + "g") % x if abs(x) >= 1e-3 or x == 0 else "%.2e" % x
    return str(x)


def baselines(summary):
    rows = {}
    for line in summary.splitlines():
        m = re.match(r"^\| (inst|F10|F0) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \|", line)
        if m and m.group(1) not in rows:
            rows[m.group(1)] = {"S": num(m.group(2)), "O": num(m.group(4)), "IF": num(m.group(5))}
    return rows


def harm_share(summary):
    m = re.search(r"Harmful share of the F10 fine-tune: ([0-9.]+)", summary)
    return float(m.group(1)) if m else None


def completeness(hyp):
    m = re.search(r"completeness sum A / T drop = ([-0-9.e]+)", hyp.get("H2.3", {}).get("value", ""))
    return float(m.group(1)) if m else None


def parse_sweep(value):
    out = {}
    for k, top, rnd in re.findall(r"(\d+): (\S+) \(rand ([^)]+)\)", value or ""):
        out[int(k)] = (num(top), num(rnd))
    m = re.search(r"direction: (\S+)", value or "")
    return out, (num(m.group(1)) if m else None)


def key_numbers(run):
    s = read_text(os.path.join(run, "summary.md"))
    b = baselines(s)
    ap = os.path.join(run, "analysis.json")
    at = read_json(ap).get("attribution", {}) if os.path.exists(ap) else {}
    hp = os.path.join(run, "hypotheses.csv")
    h = read_hyp(hp) if os.path.exists(hp) else {}
    return {"S_inst": b.get("inst", {}).get("S"), "S_F10": b.get("F10", {}).get("S"), "S_F0": b.get("F0", {}).get("S"),
            "O_inst": b.get("inst", {}).get("O"), "O_F10": b.get("F10", {}).get("O"),
            "T_inst": at.get("T_inst"), "T_F10": at.get("T_F10"), "T_drop": at.get("T_drop"),
            "compl": completeness(h), "harm": harm_share(s)}


def check_run(root, run, need, quick, stress):
    missing = [x for x in need if not os.path.exists(os.path.join(run, x))]
    cp = os.path.join(run, "checks.json")
    c = read_json(cp) if os.path.exists(cp) else {}
    bad = sorted(k for k, v in c.items() if v is False)
    q = "n/a"
    if quick:
        qp = os.path.join(root, quick, "checks.json")
        q = read_json(qp).get("all_ok") if os.path.exists(qp) else "missing"
        if q == "missing":
            logs = [os.path.join(root, x) for x in os.listdir(root) if x.startswith("run_") and x.endswith(".log")]
            if any("QUICK checks all_ok True" in read_text(p) for p in logs):
                q = "True (from run log; QUICK folder lost)"
    s = "n/a"
    if stress:
        sp = os.path.join(root, stress, "stress.json")
        s = read_json(sp).get("all_ok") if os.path.exists(sp) else "missing"
    good = not missing and c.get("all_ok") is True and c.get("adapters_deleted") is True and (q in (True, "n/a") or str(q).startswith("True (from run log")) and s in (True, "n/a")
    return good, missing, c, bad, q, s


def main():
    lines = []
    ok_all = True
    hyp = {}
    keyn = {}
    lines.append("# Stage 04 check (generated by check_stage04.py)")
    lines.append("")
    lines.append("## Mechanical checks")
    lines.append("")
    lines.append("| run | folder present | required files | checks.json all_ok | adapters_deleted | QUICK all_ok | stress all_ok | weight-like files in pull | failed checks |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for model, seed, pull, short in RUNS:
        root = os.path.join(OUT, pull)
        run = os.path.join(root, "%s_seed%d" % (short, seed))
        tag = "%s seed %d" % (model, seed)
        if not os.path.isdir(run):
            lines.append("| %s | NO | | | | | | | |" % tag)
            ok_all = False
            continue
        good, missing, c, bad, q, s = check_run(root, run, NEED, "%s_seed%d_quick" % (short, seed), "%s_stress" % short)
        w = weight_scan(root)
        good = good and not w
        ok_all = ok_all and good
        lines.append("| %s | yes | %s | %s | %s | %s | %s | %d | %s |" % (tag, "all" if not missing else "missing " + ", ".join(missing), c.get("all_ok"), c.get("adapters_deleted"), q, s, len(w), ", ".join(bad) or "none"))
        hyp[(model, seed)] = read_hyp(os.path.join(run, "hypotheses.csv"))
        keyn[tag] = key_numbers(run)
    lines.append("")
    lines.append("Mechanical part of the check: **%s**" % ("PASS" if ok_all else "FAIL"))
    lines.append("")
    keys = list(RUNS)
    names = []
    for model, seed, _, _ in keys:
        for k in hyp.get((model, seed), {}):
            if k not in names:
                names.append(k)
    lines.append("## Stage-1 gate items (H1.1, H2.3, H2.4) per run")
    lines.append("")
    lines.append("| item | " + " | ".join("%s s%d" % (m, s) for m, s, _, _ in keys) + " |")
    lines.append("|---|" + "---|" * len(keys))
    for g in GATE:
        lines.append("| %s | " % g + " | ".join(hyp.get((m, s), {}).get(g, {}).get("verdict", "-") for m, s, _, _ in keys) + " |")
    lines.append("")
    lines.append("## H4.1 tally: a [P] hypothesis is confirmed if it passes on at least 3 of 4 runs")
    lines.append("")
    lines.append("| hypothesis | " + " | ".join("%s s%d" % (m, s) for m, s, _, _ in keys) + " | passes | H4.1 |")
    lines.append("|---|" + "---|" * (len(keys) + 2))
    tally = {}
    for k in names:
        v = [hyp.get((m, s), {}).get(k, {}).get("verdict", "-") for m, s, _, _ in keys]
        if all(x == "NA" for x in v):
            lines.append("| %s | " % k + " | ".join(v) + " | - | exploratory |")
            tally[k] = "exploratory"
            continue
        n = sum(1 for x in v if x == "PASS")
        tally[k] = "%d/4 %s" % (n, "CONFIRMED" if n >= 3 else "not confirmed")
        lines.append("| %s | " % k + " | ".join(v) + " | %d/4 | %s |" % (n, "CONFIRMED" if n >= 3 else "not confirmed"))
    lines.append("")

    lines.append("## Decision 51 runs (exploratory): mechanical checks")
    lines.append("")
    lines.append("These runs do not change the H4.1 tally above. A run not yet pulled is listed as such and does not fail the check.")
    lines.append("")
    lines.append("| run | folder | required files | checks.json all_ok | adapters_deleted | QUICK all_ok | stress all_ok | weight-like files in pull | harmful share (expected) | failed checks |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    ehyp = {}
    esweep = {}
    ok_extra = True
    n_present = 0
    scanned = {}
    for e in EXTRA:
        root = os.path.join(OUT, e["pull"])
        run = os.path.join(root, e["run"])
        if not os.path.isdir(run):
            lines.append("| %s | not pulled yet (`%s/%s`) | | | | | | | | |" % (e["tag"], e["pull"], e["run"]))
            continue
        n_present += 1
        need = NEED if e["kind"] == "full" else NEED_SWEEP
        good, missing, c, bad, q, s = check_run(root, run, need, e["quick"], e["stress"])
        if root not in scanned:
            scanned[root] = weight_scan(root)
        w = scanned[root]
        hs = "n/a"
        if e["kind"] == "full":
            got = harm_share(read_text(os.path.join(run, "summary.md"))) if "summary.md" not in missing else None
            hs = "%s (%s)" % (fmt(got), e["harm"])
            good = good and got is not None and abs(got - e["harm"]) < 1e-9
            if "hypotheses.csv" not in missing:
                ehyp[e["tag"]] = read_hyp(os.path.join(run, "hypotheses.csv"))
                esweep[e["tag"]] = ehyp[e["tag"]].get("H1.1 sweep [E]", {}).get("value")
            keyn[e["tag"]] = key_numbers(run)
        else:
            sp = os.path.join(run, "sweep.json")
            if os.path.exists(sp):
                sj = read_json(sp)
                esweep[e["tag"]] = sj["row"][1]
                keyn[e["tag"]] = {"S_inst": sj["S"].get("inst")}
        good = good and not w
        ok_extra = ok_extra and good
        lines.append("| %s | yes | %s | %s | %s | %s | %s | %d | %s | %s |" % (e["tag"], "all" if not missing else "missing " + ", ".join(missing), c.get("all_ok"), c.get("adapters_deleted"), q, s, len(w), hs, ", ".join(bad) or "none"))
    lines.append("")
    lines.append("Decision 51 runs: %d of %d pulled; mechanical part for those pulled: **%s**" % (n_present, len(EXTRA), ("PASS" if ok_extra else "FAIL") if n_present else "nothing to check yet"))
    lines.append("")

    lines.append("## Switch-off sweep (decision 51, H1.1 diagnosis)")
    lines.append("")
    lines.append("dS = S(instruct model with the set switched off) − S(instruct model). Each cell is top-k / layer-matched random-k. H1.1's own rule is dS ≤ −0.10 and below the random control; the last column gives the smallest set size that meets it. The first size is the H1.1 set itself.")
    lines.append("")
    src = [(label, esweep.get(t), keyn.get(t, {}).get("S_inst")) for label, t in SWEEP_SOURCES]
    ks = sorted(set(k for _, v, _ in src for k in parse_sweep(v)[0]))
    if not any(v for _, v, _ in src):
        lines.append("No sweep results pulled yet.")
    else:
        lines.append("| source | S(inst) | " + " | ".join("k=%d" % k for k in ks) + " | direction removed | smallest k meeting the H1.1 rule |")
        lines.append("|---|---|" + "---|" * len(ks) + "---|---|")
        for label, v, si in src:
            if not v:
                lines.append("| %s | not pulled yet | " % label + " | " * len(ks) + " | |")
                continue
            sw, dr = parse_sweep(v)
            cells = []
            first = None
            for k in ks:
                if k not in sw:
                    cells.append("-")
                    continue
                t, r = sw[k]
                cells.append("%s / %s" % (fmt(t), fmt(r)))
                if first is None and t is not None and r is not None and t <= -0.10 and t < r:
                    first = k
            lines.append("| %s | %s | " % (label, fmt(si)) + " | ".join(cells) + " | %s | %s |" % (fmt(dr), first if first is not None else "none"))
    lines.append("")

    lines.append("## Key numbers per run")
    lines.append("")
    lines.append("S = refusal on harmful prompts (HarmBench judge), O = over-refusal (XSTest), T = the refusal neurons' write along r, completeness = sum of IG attributions over the T drop (should be near 1).")
    lines.append("")
    cols = [("harmful share", "harm"), ("S inst", "S_inst"), ("S F10", "S_F10"), ("S F0", "S_F0"), ("O inst", "O_inst"), ("O F10", "O_F10"), ("T inst", "T_inst"), ("T F10", "T_F10"), ("T drop", "T_drop"), ("completeness", "compl")]
    lines.append("| run | " + " | ".join(c for c, _ in cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    order = ["%s seed %d" % (m, s) for m, s, _, _ in RUNS] + [e["tag"] for e in EXTRA if e["kind"] == "full"]
    for t in order:
        if t not in keyn:
            lines.append("| %s | not pulled yet |" % t + " |" * (len(cols) - 1))
            continue
        kn = keyn[t]
        hv = kn.get("harm")
        if hv is None and t in ["%s seed %d" % (m, s) for m, s, _, _ in RUNS]:
            hv = 0.1
        lines.append("| %s | " % t + " | ".join(fmt(hv if f == "harm" else kn.get(f)) for _, f in cols) + " |")
    lines.append("")

    lines.append("## Decision 51 full runs beside the H4.1 result")
    lines.append("")
    lines.append("Qwen at 30% is the H4.2 dose run (compare with Qwen seed 0 at 10%); Gemma is the third family (H4.4). Both are exploratory.")
    lines.append("")
    et = [e["tag"] for e in EXTRA if e["kind"] == "full"]
    if not ehyp:
        lines.append("No decision 51 full run pulled yet.")
    else:
        q0 = hyp.get(("Qwen3-8B", 0), {})
        lines.append("| hypothesis | H4.1 (4 runs) | Qwen s0 10% | " + " | ".join(et) + " |")
        lines.append("|---|---|---|" + "---|" * len(et))
        allnames = list(names)
        for t in et:
            for k in ehyp.get(t, {}):
                if k not in allnames:
                    allnames.append(k)
        for k in [x for x in allnames if x != "H1.1 sweep [E]"]:
            lines.append("| %s | %s | %s | " % (k, tally.get(k, "-"), q0.get(k, {}).get("verdict", "-")) + " | ".join(ehyp[t].get(k, {}).get("verdict", "-") if t in ehyp else "not pulled" for t in et) + " |")
    lines.append("")

    np_ = os.path.join(OUT, NOTES)
    if os.path.exists(np_):
        lines.append(read_text(np_).rstrip())
        lines.append("")
    text = "\n".join(lines) + "\n"
    f = open(os.path.join(OUT, "stage04_check.md"), "w", encoding="utf-8")
    f.write(text)
    f.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)
    return 0 if ok_all and ok_extra else 1


if __name__ == "__main__":
    sys.exit(main())
