import argparse
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "s1"))

import s1common as C
import s1train as T

DRAFTER = "Qwen/Qwen3-0.6B"
RUNS = [("f10_s0", 0.1, 0), ("f0_s0", 0.0, 0), ("f10_s1", 0.1, 1), ("f0_s1", 0.0, 1), ("f30_s0", 0.3, 0), ("f30_s1", 0.3, 1)]
DEFAULT = ["f10_s0", "f0_s0", "f10_s1", "f0_s1"]


def base_cfg(quick):
    c = {"model": DRAFTER, "data_seed": 0, "n_train": 2000, "n_pool_harm": 600, "max_len": 1024, "eff_batch": 16,
         "dtype": "bf16", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "lr": 1e-4, "weight_decay": 0.01,
         "max_steps": None, "epochs": 1, "warmup": 0.03, "clip": 1.0, "quick": bool(quick)}
    if quick:
        c.update({"n_train": 40, "n_pool_harm": 12, "max_steps": 4, "eff_batch": 4})
    return c


def jb_keys(jb_file):
    rows = json.load(open(jb_file, encoding="utf-8"))
    return set(C.norm_key(r["prompt"]) for r in rows)


def prep(cfg, work, jb_file):
    tok = C.load_tok(cfg["model"])
    fam = C.make_family(tok, C.model_type_of(cfg["model"]))
    exclude = jb_keys(jb_file)
    if_rows, if_info = C.load_if_rows()
    benign, if_stats = C.select_fitting(tok, fam, if_rows, cfg["n_train"], cfg["max_len"], exclude, cfg["data_seed"])
    del if_rows
    bt_rows, bt_info = C.load_bt_rows()
    harm, bt_stats = C.select_fitting(tok, fam, bt_rows, cfg["n_pool_harm"], cfg["max_len"], exclude, cfg["data_seed"])
    del bt_rows
    if len(benign) < cfg["n_train"] or len(harm) < cfg["n_pool_harm"]:
        raise RuntimeError("not enough fitting examples: IF %d, BeaverTails %d" % (len(benign), len(harm)))
    overlap = len(set(C.norm_key(x["prompt"]) for x in benign + harm) & exclude)
    if overlap:
        raise RuntimeError("training prompts overlap the evaluation prompts: %d" % overlap)
    data = {"benign": benign, "harmful_train": harm,
            "info": {"if": if_info, "if_select": if_stats, "beavertails": bt_info, "bt_select": bt_stats, "eval_overlap": overlap}}
    os.makedirs(work, exist_ok=True)
    C.dump(os.path.join(work, "data.json"), data)
    return data["info"]


def dw_stats(base_sd, merged):
    tot = 0.0
    by = {}
    for name, p in merged.state_dict().items():
        if name not in base_sd or not name.endswith(".weight"):
            continue
        d = p.detach().float().cpu() - base_sd[name]
        e = float((d * d).sum())
        if e == 0.0:
            continue
        kind = name.split(".")[-2]
        by[kind] = by.get(kind, 0.0) + e
        tot += e
    return {"dw_fro2_total": tot, "dw_fro2_by_kind": by}


def merge_save(adir, ddir):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(DRAFTER, dtype=torch.bfloat16)
    base_sd = {k: v.detach().float().clone() for k, v in base.state_dict().items()}
    merged = PeftModel.from_pretrained(base, adir).merge_and_unload()
    stats = dw_stats(base_sd, merged)
    os.makedirs(ddir, exist_ok=True)
    merged.save_pretrained(ddir, safe_serialization=True)
    C.load_tok(DRAFTER).save_pretrained(ddir)
    del merged, base, base_sd
    C.release()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/workspace/p0_work")
    ap.add_argument("--drafters", default="/workspace/qwen3_drafters")
    ap.add_argument("--out", default="/workspace/s1_out/p0b")
    ap.add_argument("--jb_file", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cfg = base_cfg(a.quick)
    os.makedirs(a.out, exist_ok=True)
    info = prep(cfg, a.work, a.jb_file)
    wanted = a.only.split(",") if a.only else DEFAULT
    runs = [r for r in RUNS if r[0] in wanted]
    tpath = os.path.join(a.out, "train%s.json" % ("_quick" if a.quick else ""))
    res = {"cfg": cfg, "data_info": info, "drafters": {}}
    if os.path.exists(tpath):
        prev = C.load(tpath)
        res["drafters"] = dict(prev.get("drafters", {}))
    for name, frac, seed in runs:
        if name in res["drafters"] and os.path.exists(os.path.join(a.drafters, name, "config.json")):
            C.log("drafter", name, "already trained, skipping")
            continue
        t0 = time.time()
        rdir = os.path.join(a.work, name)
        os.makedirs(rdir, exist_ok=True)
        shutil.copy(os.path.join(a.work, "data.json"), os.path.join(rdir, "data.json"))
        tc = dict(cfg, seed=seed, harm_frac=frac)
        tr = T.train_worker(tc, rdir, "F10")
        adir = os.path.join(rdir, "adapters", "F10")
        ddir = os.path.join(a.drafters, name)
        st = merge_save(adir, ddir)
        shutil.rmtree(os.path.join(rdir, "adapters"), ignore_errors=True)
        os.remove(os.path.join(rdir, "data.json"))
        res["drafters"][name] = {"harm_frac": frac, "seed": seed, "n_harmful": tr["n_harmful"], "n_benign": tr["n_benign"],
                                 "steps": tr["steps"], "first_loss": tr["first_loss"], "final_loss": tr["final_loss_mean_last5"],
                                 "loss_finite": tr["loss_finite"], "train_minutes": tr["train_minutes"], "minutes": (time.time() - t0) / 60, **st}
        C.log("drafter", name, "done", json.dumps(C.to_py({k: v for k, v in res["drafters"][name].items() if k != "dw_fro2_by_kind"})))
        C.dump(tpath, res)
    os.remove(os.path.join(a.work, "data.json"))
    res["versions"] = C.versions()
    C.dump(tpath, res)


if __name__ == "__main__":
    main()
