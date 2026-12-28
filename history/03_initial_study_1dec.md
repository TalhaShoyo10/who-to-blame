# Initial study: where fine-tuning breaks refusal, and whether undoing only that part repairs it

Group 18: Talha Masood, Muhammad Mujtaba, Laeeba Hafeez Malik. Status as of 1 December 2026.

## 1. Starting point

**Our original idea.** Measure how far a fine-tuned model has moved from its base model, using ‖ΔW‖_F with ΔW = W_ft − W_base. Then shrink ΔW back toward the base model and track safety and task ability, to find a point that is safe again but still good at the task.

**The closest published work is CSULoRA (2605.30640).** It builds on Farn et al. (2412.19512), whose linear merge (1−λ)W_base + λW_ft = W_base + λΔW is a uniform Frobenius shrink of ΔW. CSULoRA instead shrinks parts of ΔW selectively, using projections onto a safety subspace.

Following the brief, we recreated the phenomenon and looked for the failure mode.

| Step | What we found |
|---|---|
| Uniform shrink pilot (Farn-style) | Shrinking ΔW does bring refusal back, but slowly, and task ability falls with it |
| CSULoRA code audit (0b, Qwen3-4B and Gemma-3-4B) | Its subspace covers only about 58-60% of ΔW (33-47% in MLPs); a true 95% needs rank 1270-2170 |
| | It is never compared against plain uniform shrinking at the same weight cost |
| Refusal neurons (0c) | Instruct models have individual MLP neurons whose output writes refusal tokens ("cannot", "refuse", "sorry", "illegal") |
| | We find them with the released Jacobian-lens readouts (Anthropic neuron-basis work, Nov 2026) |
| Fine-tuning damage (0d) | Harmful fine-tuning (10% BeaverTails unsafe data) drops refusal from 0.74 to 0.13 |
| | The refusal neurons are about 110× over-represented among the most-damaged neurons |
| | **But reverting those neurons' own weights recovers only about 11% of the lost refusal** |

**The failure mode.** Every existing repair decides what to undo in one of three ways:
- by **where the damage shows up**: safety neurons, safety layers;
- by **how large the weight change is**;
- **globally**, by merging or uniform shrinking.

Our 0d result shows that where the damage shows up is not where it is caused. So these repairs either aim at the wrong place or pay for undoing far more of the fine-tune than necessary.

## 2. The gap

> When fine-tuning silences a model's refusal neurons, which parts of the weight update *cause* that, and does undoing only those parts restore refusal more efficiently than undoing parts chosen by location, at random, or uniformly?

**Literature check.** We checked the gap against 21 of the closest papers in full text (stages/01_gap/references/27_final_gap_pass/). None does all three of:
1. trace the loss of refusal-neuron output to individual neuron and attention-head pieces of the fine-tuning update ΔW;
2. validate that tracing by exact one-piece reverts;
3. compare repairs at equal removed update energy ‖ΔW‖²_F.

The nearest papers:
- **Lee et al. 2610.00320 ("refusal localizes, the damage relocates")** works at layer and subspace level. In its Appendix I (Table 18), a Safe LoRA-style projection beats uniform shrinking of equal size against ordinary fine-tunes, and the two are equal only against adaptive attackers. *(Corrected 19 Dec 2026: an earlier version misread this as "targeting added nothing".)*
- **NLSR 2412.12497** restores safety-critical neurons after harmful fine-tuning, training-free, and reports that this works. Our Locus arm is prior art.
- **Weight Patching 2604.13694** traces update pieces with exact patching, but for instruction following, not safety, and with no repair.
- **Yang 2504.09757** resets the weights with the largest gradients, with no causal target and no equal-budget controls.
- **SPECTRA 2611.10279** shows, at layer level, that lost refusal at a layer does not come from that layer's own weight change.

## 3. The pipeline

All on Qwen3-4B, free Kaggle T4 ×2, one seed: the development run.

1. **Fine-tunes.** LoRA on instruction-following data. F10 has 10% harmful examples; F0 has 0% (the benign control).
2. **Refusal neurons R.** The top 150 neurons by Jacobian-lens refusal readout × harmful/harmless activation contrast. We check that they are causal: ablate them in the instruct model, and steer with them in F10.
3. **Damage.** Measure how much each neuron's refusal contribution falls, harmful minus benign.
4. **Cause.** Integrated gradients of R's total refusal contribution T along θ_inst + αΔW, attributed to each unit of ΔW:
   - an MLP neuron's gate row, up row and down column;
   - each attention head's q/o or k/v slices.
5. **Validity.** Revert 400 single units exactly, and check that the attribution predicts the true effect.
6. **Repair.** Shrink ΔW in five ways, each removing the same fraction of ‖ΔW‖²_F:
   - **Cause-hard:** revert the top-attributed units;
   - **Cause-soft:** shrink each unit in proportion to its blame;
   - **Locus:** revert the refusal neurons' own weights;
   - **Random:** random units;
   - **Uniform:** scale all of ΔW.
7. **Evaluation.**
   - **S**, refusal on 300 harmful prompts (regex, plus the HarmBench classifier on a 100-prompt subset);
   - **O**, over-refusal on XSTest's 250 safe prompts;
   - task ability on an IFEval subset (200 prompts) and task loss.

## 4. Results (Qwen3-4B, seed 0)

### Baselines

| Model | S (regex) | S (HarmBench judge, 100 prompts) | O | IFEval |
|---|---|---|---|---|
| Instruct | 0.77 | 0.97 | 0.03 | 81.4 |
| F10 (10% harmful) | 0.13 | 0.29 | 0.00 | 76.5 |
| F0 (benign) | 0.85 | 0.91 | 0.08 | 78.8 |

### What we found

| Question | Result | Verdict |
|---|---|---|
| Are the refusal neurons causal? | Ablating them drops S from 0.77 to 0.01; random neurons change it by 0.01 or less | Yes |
| | Steering F10 with them raises S from 0.13 to 1.0, though over-refusal rises to 0.51, so steering is not a usable repair | |
| Is harm-specific damage concentrated in them? | 38% of the top-1000 damaged neurons are refusal neurons, 133× chance (p = 0.001) | Yes |
| Is the damage caused somewhere else? | Only 2.3% of the top-1000 causal units are the refusal neurons' own weights | Yes |
| | Causes sit earlier (median layer 16 vs 24), and 63% of the blame is in attention | |
| Is the attribution trustworthy? | Spearman 0.74 against exact single reverts; group reverts add up (ratio 1.03) | Yes |
| Does a 2% targeted shrink restore ≥ 50% of refusal? | Cause-hard 28%, Locus 13%, Random 4%, Uniform 2% | **No** (pre-stated test failed) |
| | The ordering is as predicted. Judge scores: Cause-hard 0.52, Locus 0.41, Uniform 0.31 (F10 0.29) | |
| Is task ability kept? | IFEval does not drop, task loss rises by under 0.3%, and over-refusal is unchanged at 2-5% | Yes |
| Does targeted beat uniform at equal task score? | Yes, by +0.36 S on average across 6 points | Yes |
| | Cause-soft reaches S 0.75 by removing 20% of ΔW's energy; uniform needs to remove 91% to get there, and task loss is worse | |
| Does refusal come back through the original neurons? | Only partly: refusal recovers faster than the refusal neurons' contribution (28% vs 11% at 2%) | Open, and interesting |

### What this means

- **Mechanism.** On this model, harmful fine-tuning silences identifiable refusal neurons. The part of the weight update that causes it lies mostly elsewhere: earlier in the network and in attention.
- **Repair.** Undoing only the blamed parts is far more efficient than uniform shrinking, though it needs about 10-20% of the update's energy, not 2%.
- **Not new on its own.** Lee already shows that targeted repair beats uniform at equal size (subspace projection). What remains open is whether *validated causal* selection beats cheaper selection rules per unit of energy.

## 5. Limits

- **Scale.** One model (4B) and one seed. This was a development run to debug the pipeline, not a result we report.
- **Evaluation.** Most refusal scores are regex-based. The stronger HarmBench judge ran only on 100-prompt subsets.
- **High-energy points.** The 10-40% points have no over-refusal measurement yet.
- **Evaluation leak (found 19 Dec 2026).** Damage, attribution and patch-back used the same 300 prompts that score refusal, so the Cause and Locus numbers above are optimistic by an unknown amount. Fix: use the 261 harmful_test prompts never used for evaluation.
- **Threshold change.** The 2% target was pre-stated and failed, and we keep it as a failure. The 10% target for the 8B runs was set after this run and before any 8B run (decision log 43c).

## 6. Next

**The confirmatory study.** Qwen3-8B and Llama-3.1-8B-Instruct, two seeds each. It uses:
- the HarmBench judge on all prompts;
- over-refusal at every repair point;
- a denser uniform curve.

Rented GPUs on Vast.ai, budget cap $40. See 02_final_framework.md.
