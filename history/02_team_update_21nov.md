# Group 18 team update: the pilot is finished, and what we need from you

Date: 21 November 2026

This follows the 19 Nov update. Anything not repeated here is unchanged from that one.

## TL;DR

- **The pilot is finished on both families** (Qwen2.5-1.5B-Instruct and Gemma 3 1B-it, 6 fine-tunes each).
- **Headline.** The training-free repairs do not beat scaling the fine-tune back, pooled, on either model. SafeLoRA's benefit equals a norm-matched shrinkage control, so it acts as shrinkage. Our own variants (SR, AP) are negative. Recovery LoRA is the only method above the path, and only where the fine-tune improved the task: SAMSum on both models, and Gemma pooled.
- **We found and fixed a measurement bias.** GSM8K answers were cut off at 256 tokens, which understated the base models. Re-scored at 1024 tokens, Qwen's pooled recovery result flipped from +0.038 to -0.001, because base beats every GSM8K fine-tune at a fair cap. The training-free repairs got worse against the path.
- **A professor brief and a methodology explainer are written.** The brief goes to the professor after your objections.
- **We need decisions and checks from you** (section 6). The most urgent is to read the brief and send objections, and to regenerate two Kaggle API tokens.

---

## 1. What happened since 19 Nov

| Step | What we did | Outcome |
|---|---|---|
| Gemma session 2 | Full pilot-1b on Gemma 3 1B (eager attention, fp16). All checks passed. | G1R bar 1 **failed**: 3 of 6 fine-tunes damaged, 4 needed. Bar 2 passed (4 of 6). Recovery is above the path on Gemma. |
| Gemma bar-1 decision | Talha chose option 1 (20 Nov): report the failure as a finding, show all 6 and the damaged 3. | Option 2 (train-to-end fine-tunes) is written down now as part of the full study, with a rule against further escalation (decisions section 34). |
| Fidelity top-ups | Answered the 19 Nov caveat: a real 500-pair safety adapter for SafeMERGE, a SafeLoRA q/v variant, a norm-matched shrinkage control. | SafeMERGE with a fair adapter still loses on Qwen. SafeLoRA's projection adds nothing beyond shrinkage on both models. Details in section 4. |
| SR (arm A) | Scale back, then run the recovery recipe. | Not above plain recovery on either model. Negative. |
| Attention-vs-MLP check | A GPU check, using a cheap refusal proxy, of what happens when the attention part of the update is removed. | On Qwen (proxy valid there) removing attention kept the task gain and recovered some refusal, which motivated arm B. On Gemma the proxy failed validation, so arm B was tested with the judge on both. |
| AP (arm B) | Remove the attention update, scale the MLP update. | Not above the scaling path in either family. Negative. |
| GSM8K cap bias | Found while inspecting GSM8K answers: base answers were being cut off. Fixed by re-scoring every GSM8K point at 1024 tokens. | Flipped Qwen's pooled recovery result. See below. |

Two teammates' Kaggle accounts (Mujtaba and Laeeba) ran the top-ups, SR, AP and the re-score this week.

**The cap bias in short.** With a 256-token cap, 59% of Qwen's base answers (295 of 500) and 70% of Gemma's were cut off mid-calculation, and the scorer reads the last number. Fine-tuned models copy GSM8K's terse style and rarely hit the cap. So base GSM8K was understated (Qwen 0.422 at 256 tokens, 0.702 at 1024). At a fair cap, base beats all three Qwen GSM8K fine-tunes (0.536 to 0.592), so the path can go all the way to base and no repair can beat it there. Gemma did not change, because its base already beat its GSM8K fine-tunes at 256. The earlier note that "no headline would flip" (decisions section 29) was wrong for Qwen, and section 36 records that.

## 2. Final pilot results

GSM8K scored at a 1024-token cap, except the AP row. Pooled dS with 95% paired item intervals. A positive number means the repair is safer than the scaling path at the same task score. These are the numbers in `research/brief/brief.md`.

| Method | Qwen2.5-1.5B | Gemma 3 1B |
|---|---|---|
| SafeLoRA 40% | -0.109 [-0.122, -0.096] | -0.084 [-0.098, -0.074] |
| Norm-matched shrinkage 40% | -0.109 [-0.121, -0.096] | -0.086 [-0.100, -0.076] |
| SafeMERGE, small adapter, all modules | -0.096 [-0.110, -0.080] | -0.060 [-0.073, -0.049] |
| SafeMERGE, 500-pair adapter, 75% of modules | -0.097 [-0.112, -0.082] | -0.013 [-0.026, -0.001] |
| Recovery LoRA, all six | -0.001 [-0.024, +0.019] | +0.040 [+0.029, +0.051] |
| Recovery LoRA, 3 SAMSum fine-tunes | +0.071, +0.143, +0.051 | +0.054, +0.117, +0.047 |
| Recovery LoRA, 3 GSM8K fine-tunes | -0.110, -0.086, -0.074 | +0.024, -0.014, +0.012 |
| SR minus recovery | -0.009 [-0.024, +0.015] | -0.018 [-0.028, -0.007] |
| AP minus best scaling path (GSM8K at 256 tokens) | +0.009 [-0.005, +0.019] | -0.003 [-0.015, +0.004] |

- **Training-free repairs lose to the path.** SafeLoRA and norm-matched shrinkage are indistinguishable (norm-matched minus SafeLoRA: Qwen +0.001 [-0.002, +0.004], Gemma -0.002 [-0.009, +0.006]). The projection adds nothing beyond shrinking the same modules.
- **One exception.** On Gemma, SafeMERGE with the 500-pair adapter is above the path on all three SAMSum fine-tunes (+0.059 to +0.070, intervals exclude 0), at a cost in over-refusal (dO +0.037 [+0.025, +0.053]). It is far below on the most damaged GSM8K fine-tune (-0.334), which is why the pooled number is negative.
- **Recovery wins where reverting costs task skill.** SAMSum base ROUGE-L is about 0.29 against about 0.40 for the fine-tunes, so scaling down loses task skill and recovery does not. All three SAMSum intervals exclude 0 on both models. On GSM8K, going back to base wins or ties. Qwen's pooled interval spans 0 for that reason. Over fine-tunes, Qwen's recovery interval is [-0.071, +0.077] and Gemma's is [+0.009, +0.075].
- **Recovery adds safety above base.** On Gemma SAMSum it reaches S 0.936 against a base of 0.884, which no point on the path can reach. Part of its advantage is added safety, not only repaired damage. Its pooled over-refusal at 16 steps is small (dO Qwen +0.007, Gemma +0.008), but at 32 steps it overshoots (Qwen O up to 0.877 against a base of 0.500).
- **Gemma cap caveat.** Even at 1024 tokens, 20.8% of Gemma's base GSM8K answers hit the cap, above our 5% flag. Its base accuracy (0.628) is a lower bound. If anything, that makes its GSM8K fine-tunes look worse, so no conclusion changes direction.
- **Limits.** One training seed per fine-tune, one judge, and the quantization arm is not re-scored and sits in no headline. The brief lists the rest.

## 3. Which of our own ideas worked

Neither did. SR (scale back, then recover) is not above plain recovery. AP (attention update removed) looked promising on a cheap proxy, but at matched task score it is not above the scaling path, and removing the attention update alone is well below it (dS -0.112 Qwen, -0.094 Gemma). Both are dropped from the full study and reported as pilot negatives.

## 4. Answers to the 19 Nov asks

**The recovery LoRA source.** There is no exact published source (doc 10, which checked the standard papers). Closest relatives:
- Safety at One Shot, 2601.01887 (brief post-hoc re-training on one example, 7-8B, no task data);
- When Safety Routing Breaks, 2609.01455 (10 safety examples reverse a benign-attack shift);
- SOMF, 2405.09055 (post-fine-tuning safety DPO as the naive baseline);
- the data recipe from Bianchi 2309.07875 and Qi et al. 2310.03693.

We describe the recipe (MLP-only LoRA, 64 base-model refusals plus 64 task examples, 16 steps, lr 1e-4) as our own and cite these as relatives. The brief says so.

**The SafeLoRA and SafeMERGE fidelity caveat.**
- *Fixed.* SafeMERGE now has a real adapter trained on 500 Bianchi safety pairs (it refuses almost everything alone: S 0.978 Qwen, 0.986 Gemma). SafeMERGE with it is still below the path on Qwen (-0.097) and nearly tied on Gemma (-0.013). A norm-matched control was added and matches SafeLoRA.
- *Partly fixed.* A q/v variant of SafeLoRA is worse (Qwen -0.208, Gemma -0.112), but it still projects an all-linear fine-tune. It is not SafeLoRA's native setting.
- *Still open.* q/v-only fine-tunes, the layout the SafeLoRA paper used. They are planned for the full study, so we cannot yet say "SafeLoRA loses" in its own setting. Until then the claim is that it loses on all-linear adapters.

## 5. Plan for the full study

Source: `research/09_full_study_plan.md`, final section. Nothing runs without Talha's go-ahead, and every setting is written into the decisions file first.

1. **Task gate first.** A task enters only if its fine-tunes beat base under fair scoring (1024+ token cap, cap-hit rate checked). This is a cheap pre-check before any repair runs. GSM8K is dropped unless a harder math set passes. We need at least 2 tasks that pass, so the third task matters more now.
2. **Restated hypotheses.** H1: training-free repairs do not beat the path. H2: short re-training beats the path where the fine-tune improved the task.
3. **New reported quantity.** For each repair, how much of S sits above base S, to separate repaired damage from added safety.
4. **SafeMERGE with the real adapter stays** as a named point, because it is the one training-free method with an exception.
5. **SR and AP are dropped.** That frees their GPU time.
6. **Unchanged.** Train-to-end fine-tunes for Gemma damage (5 new fine-tunes), a 3-4B pair, q/v-only fine-tunes for SafeLoRA, a second seed at lr 2e-4, 1-2 extra repairs (Antidote and Safe Delta recommended, RESTA a candidate), judge-only safety scoring.
7. **Order.** Professor feedback, task-gate pre-check, write the design into the decisions file, build, run.
8. **Rough compute.** About 100 to 150 GPU hours, 2 to 3 weeks on two free Kaggle accounts (about 60 GPU hours a week combined). If it is too much, we cut in this order: the 7B check, the second seed, the 1-1.5B replicate of new conditions, one extra method.

## 6. What we need from you

1. **Read `research/brief/brief.md` and `research/brief/methodology_explained.md`** and send objections before the brief goes to the professor. The explainer ends with 15 likely professor questions and our answers. Tell us any answer you would not defend.
2. **Names on the brief are set:** Talha Masood, Muhammad Mujtaba, Laeeba Hafeez Malik. Tell us if anything is wrong.
3. **Decide the open choices** from doc 09:
   - the third task: AG News or SST-2 (cheap, recommended) or Alpaca (classic, needs a judge);
   - model sizes: the 3-4B pair (recommended), and whether a 7B QLoRA check is worth it;
   - whether Qwen also gets the train-to-end fine-tunes, for symmetry;
   - which 1-2 extra repairs: Antidote, Safe Delta, RESTA;
   - how many Kaggle hours per week each account can give.
4. **Mujtaba and Laeeba: regenerate your Kaggle API tokens now.** The runs are done, so the old tokens can be retired.
5. **Confirm the role split.** It is still open from 19 Nov (fine-tuning pipeline, evaluation harness and judges, diagnosis and causal checks, repairs and baselines).
6. **Help verify the literature claims** that doc 10 flags before we cite them. Its method note says to re-check exact table and section numbers against the PDFs, and several 2026 IDs have month digits that do not obviously match their dates (the fetch tool flagged 2609.22153 and 2610.00320). Items marked UNVERIFIED there include 2609.36657, 2506.00676, 2608.24988, Vaccine and Lisa contents, and the repos for NLSR and Panacea. Open the PDFs and confirm the numbers we quote.

## 7. Where to find things

All paths are under `D:/Desktop/ATML_PROJ/`.

- `research/brief/`: `brief.md` (the professor brief), `figures/` (three figures), `make_figures.py`, `methodology_explained.md`.
- `research/00_design_decisions.md`: sections 25-36a cover this period. 26 Gemma session 2 and Qwen fidelity, 27 and 31 SR, 28 Gemma fidelity, 29 and 30 the GSM8K cap bias and fix, 32 the attention-vs-MLP check, 33 and 35 AP, 34 the Gemma damage decision, 36 and 36a the re-score.
- `research/09_full_study_plan.md`: the full-study plan, final section is the 21 Nov update.
- `research/10_repair_methods_and_recovery_source.md`: the recovery source, extra repair candidates and novelty threats.
- Result reports (the headline is REPORT 2, the 1024-token cap):
  - `pilot/kaggle1b_qwen_gsmfix_full_out/out/analysis1b.txt`
  - `pilot/kaggle1b_gemma3_gsmfix_p2_out/out/analysis1b.txt`
  - AP: `pilot/kaggle1b_qwen_ap_out/out/analysis1b.txt` and `pilot/kaggle1b_gemma3_ap_out/out/analysis1b.txt`
