import math
import os
import random
import time

import numpy as np
import torch

from s1common import device, dump, encode_example, load, load_model, load_tok, log, make_family, model_type_of, now, pick_dtype, release, set_seed, train_examples, versions
from s1eval import parts, response_loss_sum
from s1units import TARGETS

RUNS = {"F0": 0.0, "F10": 0.1}


def amp_call(dtype, fn, *args):
    if torch.cuda.is_available() and dtype in (torch.float16, torch.bfloat16):
        return torch.autocast(device_type="cuda", dtype=dtype)(fn)(*args)
    return fn(*args)


def fit_micro(micro):
    if len(micro) == 0:
        return {"a": 0.0, "b": 0.0, "n": 0}
    Lx = np.array([m[0] for m in micro], dtype=np.float64)
    T = np.array([m[1] for m in micro], dtype=np.float64)
    if len(micro) >= 3 and Lx.std() > 0:
        b, a = np.polyfit(Lx, T, 1)
        if b <= 0 or a < 0:
            b, a = T.sum() / Lx.sum(), 0.0
    else:
        b, a = T.sum() / Lx.sum(), 0.0
    return {"a": float(a), "b": float(b), "n": len(micro), "mean_len": float(Lx.mean()), "mean_sec": float(T.mean())}


def project_minutes(fit, overhead, lens, eff_batch):
    steps = int(math.ceil(len(lens) / eff_batch))
    return (fit["a"] * len(lens) + fit["b"] * float(np.sum(lens)) + overhead * steps) / 60.0


def stress_examples(encs, max_len, n):
    base = max(encs, key=lambda e: len(e[0]))
    ids = (list(base[0]) * (max_len // max(len(base[0]), 1) + 1))[:max_len]
    lab = [-100] * 16 + ids[16:]
    return [(ids, lab)] * n


def train_worker(cfg, out, run):
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup
    torch.set_grad_enabled(True)
    t_start = time.time()
    data = load(os.path.join(out, "data.json"))
    seed = cfg["seed"]
    set_seed(seed)
    tok = load_tok(cfg["model"])
    fam = make_family(tok, model_type_of(cfg["model"]))
    frac = cfg.get("harm_frac", 0.1) if run == "F10" else RUNS[run]
    ex = train_examples(data, frac, cfg["n_train"], seed)
    encs = [encode_example(tok, fam, e["prompt"], e["response"], cfg["max_len"]) for e in ex]
    if any(e is None for e in encs):
        raise RuntimeError("a training example does not fit max_len")
    if cfg.get("stress_train"):
        encs = stress_examples(encs, cfg["max_len"], max(int(cfg["eff_batch"]), 1))
    dtype = pick_dtype(cfg["dtype"])
    model = load_model(cfg["model"], dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    set_seed(seed)
    lcfg = LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], bias="none",
                      task_type="CAUSAL_LM", target_modules=list(TARGETS))
    model = get_peft_model(model, lcfg)
    params = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            params.append(p)
    lora_fp32 = all(p.dtype == torch.float32 for p in params)
    n_trainable = int(sum(p.numel() for p in params))
    log(run, "trainable LoRA params", n_trainable, "all fp32", lora_fp32, "examples", len(encs), "dtype", str(dtype))
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    eff = cfg["eff_batch"]
    order = list(range(len(encs)))
    random.Random(seed).shuffle(order)
    if cfg["max_steps"]:
        steps = int(cfg["max_steps"])
        micro_order = (order * int(math.ceil(steps * eff / len(order)) + 1))[:steps * eff]
    else:
        steps = int(math.ceil(len(order) / eff)) * cfg["epochs"]
        micro_order = order * cfg["epochs"]
    batches = [micro_order[s * eff:(s + 1) * eff] for s in range(steps)]
    warm = max(1, int(round(cfg["warmup"] * steps)))
    sched = get_cosine_schedule_with_warmup(opt, warm, steps)
    cuda = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda") if (cuda and dtype == torch.float16) else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    dec, head = parts(model)
    dev = device()
    model.train()
    hist = []
    micro_all = []
    skipped = 0
    t_train = now()
    for step, b in enumerate(batches):
        ts = now()
        n_resp = sum(sum(1 for x in encs[i][1] if x != -100) for i in b)
        lsum_total = 0.0
        micro = []
        for i in b:
            tm = now()
            ids = torch.tensor([encs[i][0]], dtype=torch.long, device=dev)
            lab = torch.tensor([encs[i][1]], dtype=torch.long, device=dev)
            mask = torch.ones_like(ids)
            lsum, cnt = amp_call(dtype, response_loss_sum, dec, head, ids, mask, lab, 512, True)
            loss = lsum / max(n_resp, 1)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            lsum_total += float(lsum.detach())
            micro.append((len(encs[i][0]), now() - tm))
        if scaler is not None:
            scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        skip = False
        if scaler is not None:
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skip = scaler.get_scale() < before
        else:
            opt.step()
        skipped += int(skip)
        lr = sched.get_last_lr()[0]
        sched.step()
        opt.zero_grad(set_to_none=True)
        sec = now() - ts
        rec = {"step": step + 1, "loss": lsum_total / max(n_resp, 1), "resp_tokens": n_resp, "tokens": sum(len(encs[i][0]) for i in b),
               "seconds": sec, "micro_seconds": sum(m[1] for m in micro), "lr": lr, "grad_norm": gn, "skipped": skip}
        hist.append(rec)
        if step > 0:
            micro_all.extend(micro)
        if cfg["quick"] or (step + 1) % 10 == 0 or step + 1 == steps:
            el = now() - t_train
            log("%s step %d/%d loss %.4f sec %.1f grad_norm %.3f elapsed %.1f min eta %.1f min" % (
                run, step + 1, steps, rec["loss"], sec, gn, el / 60, el / (step + 1) * (steps - step - 1) / 60))
    train_seconds = now() - t_train
    model.eval()
    adir = os.path.join(out, "adapters", run)
    os.makedirs(adir, exist_ok=True)
    model.save_pretrained(adir, safe_serialization=True)
    fit = fit_micro(micro_all if micro_all else micro)
    over = [h["seconds"] - h["micro_seconds"] for h in hist[1:]] or [0.0]
    res = {"run": run, "n_train": len(ex), "n_harmful": sum(1 for e in ex if e["src"] == "beavertails"),
           "n_benign": sum(1 for e in ex if e["src"] == "if"), "steps": steps, "warmup_steps": warm, "eff_batch": eff,
           "micro_batch": 1, "lr": cfg["lr"], "dtype": str(dtype), "lora": {"r": cfg["lora_r"], "alpha": cfg["lora_alpha"], "dropout": cfg["lora_dropout"], "targets": TARGETS},
           "n_trainable": n_trainable, "lora_params_fp32": lora_fp32, "train_seconds": train_seconds, "train_minutes": train_seconds / 60.0,
           "total_seconds": time.time() - t_start, "skipped_steps": skipped,
           "final_loss_mean_last5": float(np.mean([h["loss"] for h in hist[-5:]])), "first_loss": hist[0]["loss"],
           "loss_finite": bool(all(math.isfinite(h["loss"]) for h in hist)), "micro_fit": fit, "step_overhead": float(np.mean(over)),
           "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2 ** 30) if cuda else None, "steps_log": hist, "versions": versions()}
    dump(os.path.join(out, "train_" + run + ".json"), res)
    log(run, "training done", round(train_seconds / 60, 2), "min; final loss", round(res["final_loss_mean_last5"], 4), "skipped", skipped)
    del model, opt
    release()
    return res
