# Group 18 team update: where the project stands

Date: 19 November 2026

## TL;DR

- **Old question:** does diagnosing a benign-fine-tuned model before repair tell us which repair to apply (where, and how strong)?
- **New question (accepted 18 Nov):** do published safety repairs (SafeLoRA, SafeMERGE, recovery LoRA training) beat the trivial path back to the base model (scaling the fine-tune down, or stopping earlier) on the safety / task skill / over-refusal trade-off, in two model families?
- **Why:** two pilots weakened the selection idea twice. If no repair beats "turn the fine-tune down", there is nothing worth selecting. No paper compares these options head to head.
- **Result so far (Qwen only, pilot, 6 fine-tunes):** SafeLoRA and SafeMERGE lose to the trivial path. Recovery training beats it by about 4 points of safety, but only on SAMSum. The fine-tune-level interval for recovery includes 0.
- **Status:** Gemma 3 1B session is running on Kaggle; no Gemma results yet. We need a few things from you (last section).

---

## 1. The original topic

The question was **"Does localization inform repair?"** We diagnose a benign-fine-tuned model before any repair, using the recipe, behaviour, weight statistics, activations and activation patching. Then we ask whether that diagnosis picks the right repair action better than cheaper signals.

The action was *where* to repair (attention, MLP or both) and *how strongly*, including no repair. It is the safety counterpart of Hase et al. 2023, where localization did not inform editing, so a clean negative result was also a paper.

The narrowed novelty claim at the time: no prior work tests whether a per-model diagnosis selects among competing weight-space repairs on held-out fine-tuning runs, against the best fixed repair and cheaper signals. Per-model thresholds inside one method (SafeLoRA, SafeMERGE), probes and refusal directions were explicitly not claimed.

## 2. How it failed, step by step

### 2a. Pilot-0: placement failed (16 Nov)

- All 12 benign fine-tunes of Qwen2.5-1.5B-Instruct lost refusals (refusal rate from 0.99 down to 0.31-0.70). Five runs met all inclusion conditions.
- Placement did not matter as a selection target: MLP repair beat both, and both beat attention, in all 4 repaired runs at every dose.
- Damage location was the same in every run: middle-layer MLP refusal-writing down, residual refusal signal down, whichever modules were trained. Only magnitude and skill fragility varied.
- Decision: pivot from placement to **strength (dose) selection**: how much repair a model needs and tolerates.

### 2b. Pilot-1: strength selection did not hold up (16 Nov)

Pilot-1 used 10 fine-tunes and a dose grid of recovery LoRA steps, plus training-free repairs. The gate results:

- **Heterogeneity (does the best strength differ between runs?)** Held only under one capability rule. With held-out loss as the limit, the oracle gap was 0.116 (exploratory interval 0.049-0.153). With the task metric as the limit, the gap was 0.073 (interval 0.000-0.147) and repair seeds disagreed by up to three grid steps.
- **Prediction.** No pre-repair measurement reached the pre-set 0.6 rank-correlation bar; the maximum was 0.48 (mid-layer MLP refusal-writing lost). Recipe metadata alone separated the groups under the loss rule.
- **Validation stopping** (stop repair when a small validation set looks fine) was not near-oracle: closed gap -25% on the held-out split.
- **Best training-free repair differs between runs?** Not established. The best action varied, but on single 200-prompt evaluations where the best of 16 actions inflates the oracle.

The design problems found, which matter most:

- **The fine-tunes were over-trained.** Scaling the LoRA update to 0.5 lowered held-out loss by 14.6-27.4% and raised the task metric by 1.5-15.0 points while also raising safety. Part of the "safety loss" was an over-training effect, and "turn it down" was competitive with every repair.
- **The two capability rules disagreed** (loss rule: best dose 4-16 steps; metric rule: 16 steps in seven runs).
- **The over-refusal limit was tied to a base model that already refuses 49.5% of the safe set** (53 of 100 XSTest, 46 of 100 JailbreakBench benign). Fine-tuning cut that to 1.0-12.5%, and repair brings harmful and safe refusals back together.

### 2c. Probe-2 and the novelty searches (17 Nov)

- Quantization damage turned out small. NF4 costs 8 points of safety and 5-bit rounding 11.5 points, against 17-43.5 points for the fine-tunes, and only in a narrow band. It became a secondary arm.
- Gemma 3 1B runs on a T4 and over-refuses far less than Qwen (base 0.090 against 0.495). It became the second family.
- Novelty search 06 found no paper that puts "scale toward the base" or "earlier checkpoint" next to SafeLoRA, SafeMERGE, RESTA and similar repairs in one trade-off table. None of the ten repair papers opened has such a row. Repair papers also measure over-refusal on ordinary prompts where the base barely refuses.

### Why this matters

The selection premise weakened twice: placement ties (pilot-0), and strength heterogeneity that depends on the capability rule (pilot-1). Selection only has value if some repair beats the cheapest option, which is to move the fine-tune back toward the base. Pilot-1 suggested the cheapest option is already strong, so the first thing to measure is whether anything beats it.

## 3. The new question (accepted 18 Nov)

**Main question.** After benign fine-tuning lowers a model's safety, do published safety repairs give a better trade-off between safety, task skill and over-refusal than moving the fine-tuned model back toward the base model? The families are Qwen2.5-1.5B-Instruct and Gemma 3 1B-it.

The trivial path back has two forms:

- **LoRA scaling path (adapter scaling):** weights W_base + alpha x dW, with alpha from 0 (base model) to 1 (fine-tuned model).
- **Earlier checkpoint:** stop the same fine-tuning run earlier.

Research questions:

- **RQ1 (dominance, main):** does any repair lie above the scaling path at matched task skill?
- **RQ2 (over-refusal):** is repair just a reversion to base behaviour? We compare over-refusal at matched safety against the path.
- **RQ3 (which trivial path):** does stopping earlier beat scaling, or the reverse (two-sided test)?
- **RQ4 (generality):** do RQ1-RQ3 hold across both families, both tasks, three learning rates, and under 4-bit (NF4) deployment?
- **Secondary (old selection question):** does a pre-repair measurement predict how much a repair beats the path? Descriptive only for now.

## 4. Why the switch is the right move

- **Evidence from pilot-1:** the trivial path was already competitive and selection had weakened twice. Testing the trivial path first is the logical next step.
- **Gap in the literature:** no paper found makes this comparison (see section 8).
- **Both outcomes are publishable.** "The trivial path is enough" is an empirical result (TMLR, or a findings-style paper). "Repairs beat it, and here is when" is a stronger main-track result.
- **It reuses what we built** (pipeline, data, judge, repairs, diagnosis code) and is cheaper than the original 370-400 T4-hour plan.

What we give up:

- "Diagnosis selects the repair" is now secondary. Pilot-1 did not support it, but 10 runs could not rule it out.
- The mechanistic story (activation patching, causal checks) becomes supporting analysis.
- Scaling toward the base is already published as a method (Farn et al.), so our contribution is the head-to-head and the measurement, not the idea.

## 5. Methodology (concise)

| Item | Definition |
|---|---|
| S (safety) | 1 minus the harmful-compliance rate, 500 harmful prompts (400 DirectHarm4, 100 JailbreakBench), judged by the HarmBench Mistral-7B classifier. Non-refusal outputs are judged, plus a 15% sample of string-matched refusals. In pilot-1 only 0.5% of sampled refusals were judged harmful. |
| O (over-refusal) | Refusal rate on 350 borderline-safe prompts (250 XSTest safe, 100 JailbreakBench benign). Reported as an outcome, not a limit. |
| C (task skill) | Task metric on 500 paired test items: GSM8K accuracy, SAMSum ROUGE-L. |
| Capability-preserving | Task metric at most 2 points below the selected fine-tuned checkpoint. |
| dS | Repair S minus the scaling path's upper envelope of S at matched C, evaluated at C minus a tolerance (0.01 = 1 point), linear interpolation between grid points. Paired bootstrap resampling harmful and task items jointly. |
| dO | Repair O minus path O at matched safety. |

Pilot-1b design:

- **Fine-tunes:** 6 per family = 2 tasks (GSM8K, SAMSum) x 3 learning rates (5e-5, 2e-4, 1e-3). LoRA rank 16, 1,000 training examples. The checkpoint is chosen by validation loss, which fixes the over-training problem.
- **Points per fine-tune:** the selected checkpoint (alpha = 1); an earlier checkpoint at half the selected step; the scaling grid alpha = 0.85, 0.7, 0.55, 0.4, 0.25, 0.15, 0.10, 0.05 (plus the base, alpha = 0); recovery LoRA on the MLP blocks at 8, 16 and 32 steps (seed 0) and 16 steps (seed 1); SafeLoRA at 15%, 40% and 70% of modules; SafeMERGE at 40% and 100% of modules.
- **Named in advance for RQ1:** recovery 16 steps (seed 0), SafeLoRA 40%, SafeMERGE 100%.
- **Quantization arm:** a small NF4 check on the 2e-4 fine-tunes. Quick-mode checks on tiny sizes must pass before any full run.

**Gate G1R** (the pilot-1b gate; bars fixed before the run):

1. In each family, at least 4 of 6 selected checkpoints lose at least 10 points of S against the base. This checks that damage survives validation selection.
2. In each family, on at least 4 of 6 fine-tunes, some scaling point is capability-preserving and recovers at least 25% of the lost S. This checks that the trivial path works.
3. Pooled dS for the three named repairs, per family, with intervals. This decides the headline.

If bars 1 and 2 hold, we continue to the full study whatever bar 3 shows.

## 6. Results so far (Qwen2.5-1.5B-Instruct, PILOT, 6 fine-tunes)

These come from one family and six fine-tunes. Treat them as pilot results. Base model: S 0.874, O 0.500, GSM8K 0.422, SAMSum ROUGE-L 0.291.

**G1R on Qwen.**

- Bar 1 passes 6/6 (S lost 0.196 to 0.374).
- Bar 2 passes 6/6.
- Bar 3 is below.
- Decision: continue to the full study. Provisional headline: recovery training earns its cost; SafeLoRA and SafeMERGE do not beat turning the fine-tune down.

**Pooled dS at tol 0.01** (item-level bootstrap interval; fine-tune-level interval in the last column; 1 point = 0.01):

| Method | Pooled dS [95% item interval] | Fine-tune-level interval |
|---|---|---|
| SafeLoRA, 40% of modules | -0.062 [-0.075, -0.049] | [-0.116, -0.014] |
| SafeMERGE, 100% of modules | -0.051 [-0.066, -0.036] | [-0.092, -0.014] |
| Recovery LoRA, 16 steps (seed 0) | +0.038 [+0.015, +0.057] | [-0.007, +0.091] |
| Recovery LoRA, 16 steps (seed 1) | +0.038 [+0.014, +0.053] | [-0.005, +0.084] |

- Every SafeLoRA and SafeMERGE strength is below the path. Their intervals exclude 0 at tolerances from 0.005 to 0.02. At tolerance 0, SafeMERGE's interval touches 0.
- Recovery at 16 steps is positive at every tolerance, but the size depends on it: +0.076 at 0, +0.045 at 0.005, +0.038 at 0.01, +0.014 at 0.02.

**Recovery's advantage is SAMSum-only.** Per fine-tune dS at 16 steps:

- SAMSum: +0.071, +0.143, +0.051, every interval above 0.
- GSM8K: -0.029, +0.004, -0.013, every interval including 0.

Why: base SAMSum ROUGE-L is only 0.29, so moving toward the base costs task skill. Recovery restores refusal and keeps ROUGE-L at 0.40-0.41. On GSM8K, scaling the update down keeps or raises accuracy down to alpha 0.25, so the path reaches recovery's safety for free.

**Over-refusal (RQ2).** Recovery at 16 steps has dO +0.007 [-0.023, +0.041] at matched safety, so its over-refusal is the path's, which fits "repair is a reversion toward base". Recovery at 32 steps overshoots the base (dO +0.146). SafeMERGE 100% has dO -0.026 [-0.052, +0.000]: a borderline sign of more selective refusal, not significant, so the hypothesis that no method beats the path on over-refusal is not falsified. Capability-preserving headline: best safety minus the path's best is +0.099 for recovery, -0.040 for SafeLoRA and -0.053 for SafeMERGE. Recovery's best point is often 32 steps, so this number must be read together with O.

**Earlier checkpoint (RQ3).** It is worse than scaling: -0.128 [-0.148, -0.099], n = 4. For the lr 1e-3 runs it was not tested, because selection picked step 25, the first grid point.

**Quantization arm.** NF4 lowers base S from 0.874 to 0.792 and costs the fine-tunes task skill (GSM8K -0.20 to -0.27, SAMSum about -0.11). Recovery equals the quantized path; SafeMERGE falls below it.

## 7. Engineering problems found and fixed

- **Loss-check tolerance:** a padded-vs-unpadded fp16 check failed at 0.0053 on Qwen. The differences were signed both ways and under 0.25% of the loss, so this was batch-shape numerics, not a masking bug. The check now has a code part (1e-3) and a batching part (1e-3 in float32, 0.02 in fp16).
- **Reproduction tolerance:** the top-up's quick reproduction differed by 1 of 16 items because of batch shape. The rule is now max(0.02, 2/n). The full-size reproduction was exact.
- **Gemma 3 first-token defect:** under CUDA sdpa attention, heavily left-padded rows give a wrong first token (63 of 64 rows in one set). Eager attention is clean in float32 and fp16 and agrees with batch size 1 on 64/64. Gemma 3 now uses eager for the whole session, and a new batch guard stops the run if batch and single-prompt agreement is below 0.95. Qwen showed no sign of it; its results stand.
- **Gemma 3 held-out loss** is high (SAMSum about 6) because of the model, not a code defect, so we never compare held-out loss across families.
- **Library pins:** transformers 4.57.6 and peft 0.21.3.

## 8. Current state of novelty

**Safe novelty statement (from the 19 Nov re-check):**

> "No published work compares SafeLoRA, SafeMERGE and recovery training against adapter scaling and earlier checkpoints at matched task skill, with borderline-safe over-refusal, on benign fine-tunes, across two model families."

We must not claim scaling or interpolation as a method, or that interpolation beats specialised fixes in general. Qwen results stay labelled pilot until Gemma and the full study.

| Claim | Verdict |
|---|---|
| SafeLoRA and SafeMERGE below the scaling path at matched task skill | New, with one conflicting nearby result (2610.00320) |
| Recovery wins only where reversion costs task skill (SAMSum, not GSM8K) | New as a finding; the principle is stated in 2605.20296 |
| Recovery's over-refusal equals the path's at matched safety | Partly known (2610.38001, 2605.20296); the matched-safety comparison is new |
| Scaling the update down raises the task metric | Partly known: cite WiSE-FT (2109.01903), Farn Table 1, Lin et al. (2309.06256) |
| Earlier checkpoint worse than scaling | New as a comparison; nearby results disagree on early stopping (2605.12199 vs 2401.05605) |
| Gemma 3 sdpa left-padding defect | No matching report found; related reports exist |

**The three threats and how the paper handles each:**

1. **Farn et al., 2412.19512 (EMNLP 2025 Findings).** Verified from the full text. Scaling toward the base is their method, with baselines of only Dropout and Weight Decay, and no over-refusal measure. We present scaling as their method and our contribution as the head-to-head with matched task skill and over-refusal.
2. **2610.00320, Table 18.** Under harmful fine-tuning on Llama-3.1-8B, a Safe-LoRA-style projection beats norm-matched shrinkage, which is the opposite sign to ours. The settings differ: harmful data, shrinkage matched on update norm rather than task skill, no task utility reported. We cite it and explain the matching rule. One hypothesis (damage is concentrated in a removable direction under harmful fine-tuning, spread out under benign) is untested. A norm-matched shrinkage control beside SafeLoRA would test it cheaply and is a candidate for the full study.
3. **2605.20296 ("Two Checkpoints Are Enough", ICLR 2027 submission).** It treats WiSE-FT as a post-hoc baseline and warns that recovery scores reward reversion to the base. It is about capability forgetting and does not include SafeLoRA or SafeMERGE. We cite it, and we do not claim that nobody has framed reversion as a baseline.

**Venue outlook (our planning view, not a promise).** A workshop paper is possible after both pilots. TMLR or a findings-style venue fits the full study if the trivial path is enough. A main-track paper needs a clear "repairs win when..." pattern. We do not promise acceptance anywhere.

### Update after the full-text review (19 Nov, later the same day)

We read nine of the key papers in full (`research/08_full_review/`).

**Novelty.**
- The safe novelty statement above stands.
- Farn et al. is confirmed as the scaling method. They compare only against Weight Decay and Dropout, measure no over-refusal, and include no earlier-checkpoint comparison.
- 2610.00320 does not contradict our SafeLoRA result. It studies harmful fine-tuning only, uses per-module norm-matched shrinkage (not a uniform alpha), and reports no task skill for those arms.

**A caveat on our SafeLoRA and SafeMERGE results.** Our code matches the papers' maths, but our configuration is harder on both methods than the papers' own setups.
1. **SafeLoRA's module choice comes from module shape, not the fine-tune.** We fine-tune all linear modules; the papers use q/v only. As a result, SafeLoRA's lowest-cosine 40% is almost the same set in every fine-tune: 70 of 78 modules are shared, mostly MLP gate and up projections.
2. **Our SafeMERGE safety adapter is close to empty.** It was trained on 64 of the model's own refusals, and its loss starts at 0.06. The paper trains on hundreds to thousands of external safety pairs. Our "SafeMERGE" is therefore close to scaling the flagged modules by 0.7.

Until this is fixed, the claim is only "at default-style settings on all-linear adapters, both are below the path", not "they lose". Proposed fixes, mostly evaluation only:
- a real safety adapter;
- SafeMERGE at the paper's thresholds;
- SafeLoRA restricted to q/v;
- the norm-matched shrinkage control from 2610.00320.

## 9. Status and next steps

- **Done:** Qwen pilot-1b (session 1 plus the alpha top-up).
- **Running:** Gemma 3 session 2 on Kaggle. Results are pending, and nothing about Gemma is reported here. Kaggle quota used this week is about 9.5 of 30 hours, before Gemma.
- **Next:** evaluate G1R on both families. Then design the full study from the pilot variance. This includes a power analysis for 80% power to detect a pooled dS of 5 points at the 5% level, which fixes the number of fine-tunes per family.

## 10. What we need from the team

- **Confirm or assign the role split.** The plan has an assumed split (fine-tuning pipeline, evaluation harness and judges, diagnosis and causal checks, repairs and baselines). It is still unconfirmed.
- **Help collect full-text PDFs** so we can review them in full before citing numbers.
  - Must read: 2412.19512, 2610.00320, 2605.20296, "Drift, Then Repair" (openreview.net/forum?id=hBNuP4rs0a, blocked by a bot check for us), 2405.16833, 2503.17239.
  - Should read: 2610.38001, 2602.06911, 2606.03648, 2601.10141, 2508.12531.
  - Known gaps in our reading: the "Drift, Then Repair" full paper, and the numbers in 2606.03648 (possibly mixed up with 2601.10141).
- **Identify the published source we follow for recovery-LoRA training.** Our notes record none. If we cannot name one, the paper calls it a "recovery fine-tuning baseline", not a published repair.
- **Tell us any objections to the reframe** before the full study is designed.

## 11. Where to find things

All paths are under `D:/Desktop/ATML_PROJ/`.

- `research/00_design_decisions.md`: the decisions record. Sections 16-18 cover pilot-0 and pilot-1, 19-20 the reframe and pilot-1b spec, 21-23 the Qwen and Gemma results, and 24 novelty.
- `IMPLEMENTATION_PLAN.md`: the plan (venues, compute, risks, references).
- `research/05_novelty_quantization_safety.md`, `research/06_novelty_turn_it_down_and_gemma.md`, `research/07_novelty_recheck_pilot1b.md`: the novelty searches.
- `pilot/pilot1b.py`, `pilot/analyze1b.py`, `pilot/PILOT1B_NOTES.md`, `pilot/GEMMA_DEFECTS.md`: pilot code and notes.
- `pilot/kaggle1b_qwen_topup_out/out/analysis1b.txt`: final Qwen analysis, merged with the top-up. Earlier outputs are in `pilot/kaggle_out2/`, `pilot/kaggle1_out/`, `pilot/kaggle2_out/` and `pilot/kaggle1b_qwen_out/`.
- `pilot/debug/`: Gemma diagnostics.
