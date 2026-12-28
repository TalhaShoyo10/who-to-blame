# Final research framework: cause-targeted repair of safety damage from fine-tuning

Group 18: Talha Masood, Muhammad Mujtaba, Laeeba Hafeez Malik. Final as of 1 December 2026. The initial study is in 01_initial_study.md.

## 1. Problem and gap

Fine-tuning an aligned model on data that is even partly harmful removes its refusal behaviour. The standard post-hoc fix pulls the fine-tuned weights back toward the aligned ones. Repairs choose what to pull back in one of three ways:
- **uniformly:** a linear merge, W_inst + λΔW (Farn et al.);
- **by where the damage shows:** safety neurons, safety layers or a safety subspace (SafeLoRA, CSULoRA, Lee et al.);
- **by weight importance:** Safe Delta, Yang et al.

**Gap.** No published work identifies which parts of the fine-tuning update ΔW *cause* refusal to be lost, checks that identification, and tests whether undoing only those parts is more efficient than the alternatives. Efficient here means more refusal restored per unit of update removed.

The closest work:
- **Lee et al. (2610.00320), Appendix I, Table 18:** a Safe LoRA-style subspace projection beats uniform shrinking of equal size against ordinary harmful fine-tunes (0.88-0.96 vs 0.48-0.78 refusal). The two are equal only against adaptive attackers. So targeted repair beating uniform at equal size is already shown, for subspace targeting. *(Corrected 19 Dec 2026: an earlier version said Lee found targeting no better than uniform; that misread the table.)*
- **NLSR (2412.12497)** restores safety-critical neurons after harmful fine-tuning and reports that this works. Our Locus arm is therefore prior art, not new.
- **Open question:** which rule for choosing what to undo (validated causal blame, weight-change size, gradient × change, NLSR-style neurons, subspace projection) gives the most safety per unit of removed update energy. No paper compares these rules head-to-head at equal energy.

## 2. Contributions

- **C1, cause is not locus, at unit level.** The ΔW units that silence the refusal neurons are mostly not those neurons' own weights. We attribute blame with integrated gradients over individual neuron and attention-head slices of ΔW, and validate it by exact single-unit reverts.
- **C2, equal-energy efficiency.** Shrinking only the blamed units restores more refusal than:
  - reverting the refusal neurons' own weights (Locus);
  - random units;
  - uniform shrinking.

  All arms remove the same update energy ‖ΔW‖²_F, and the comparison also holds at equal task score.
- **C3, behavioural vs mechanistic restoration.** We measure how much refusal returns (S) separately from how much of the original refusal neurons' contribution returns (T). This shows whether the repair restores the original mechanism or compensates elsewhere.

**One-sentence claim (revised 19 Dec 2026, under discussion):** tracing the damage to individual neurons and heads, and validating that tracing, tells us which parts of the update to undo; we test whether that rule gives more safety per unit of removed energy than cheaper rules and than uniform shrinking, and whether the restored refusal runs through the original refusal neurons. The equal-size advantage of targeted over uniform repair is not itself new (Lee, Table 18).

## 3. Research questions and hypotheses

**Hypothesis types:**
- **[P] pre-stated:** the threshold was fixed in the decision log (43c) before the confirmatory runs;
- **[E] exploratory:** reported, not tested.

**Notation:**
- S: refusal rate on harmful prompts, HarmBench classifier.
- O: over-refusal on safe prompts (XSTest).
- T: the refusal neurons' total contribution to the refusal direction.

### RQ1. Locus: where does the damage show up?

| ID | Hypothesis | Test and threshold |
|---|---|---|
| H1.1 [P] | Instruct models have refusal-writing MLP neurons that causally drive refusal | Mean-ablating them lowers S by ≥ 0.10 and by more than layer-matched random sets; steering F10 with them raises S by ≥ 0.10 and by more than random |
| H1.2 [E] | Harmful fine-tuning silences them disproportionately | Enrichment among the top-damaged neurons |
| H1.3 [P] | The harm-specific damage (harmful minus benign fine-tune) is concentrated in them | Share of positive harm-specific damage vs 1000 layer-matched random sets, p < 0.01 |

### RQ2. Cause: where is the damage caused? (C1)

| ID | Hypothesis | Test and threshold |
|---|---|---|
| H2.3 [P] | The units of ΔW that cause the loss of T are mostly not the refusal neurons' own slices | R's own slices are < 10% of the top-1000 attributed units; also report median layer and attention share |
| H2.4 [P] | The attribution is valid at fine-tuning scale | Spearman(attribution, exact single-unit revert effect) ≥ 0.5 over 400 units; group reverts approximately additive |

### RQ3. Repair: does undoing only the causes work better? (C2, C3)

| ID | Hypothesis | Test and threshold |
|---|---|---|
| H3.1 [P] | Cause-targeted shrinking restores refusal at moderate update cost, and the controls do not | At 10% of ‖ΔW‖²_F: Cause recovers ≥ 50% of lost S; Locus, Random and Uniform each ≤ 20%. The 2% point is also reported, and it failed on the development model |
| H3.2 [P] | The repair works through the original refusal neurons | T recovers ≥ 50% at the H3.1 budget. Reported against S recovery as the C3 measurement |
| H3.3 [P] | Task and over-refusal are kept | IFEval relative drop ≤ 10%, task-loss relative rise ≤ 10%, O rise ≤ 0.05 |
| H3.4 [P] | At matched task score, cause-targeted shrinking gives higher S than uniform shrinking (targeted vs uniform at matched task score; Lee shows the equal-size version for subspace projection) | Mean S advantage > 0 over the 8-point uniform curve (λ = 1 … 0) vs the cause-soft curve (1-40% energy), matched IFEval within 1 point |

### RQ4. Generality

| ID | Hypothesis | Test |
|---|---|---|
| H4.1 [P] | RQ1-RQ3 hold on both model families | Same pipeline and thresholds on Qwen3-8B and Llama-3.1-8B-Instruct, 2 seeds each; a hypothesis is confirmed if it passes on at least 3 of 4 runs |
| H4.2 [E] | The causal set and the repair advantage depend on the harmful-data share | 0 / 10 / 30% harmful (stage 4, only if budget remains) |
| H4.3 [P] | Benign instruction data does not lower refusal for this task | S(F0) − S(instruct) > 0 |

## 4. Experimental design

**Models.**
- Qwen3-8B and Llama-3.1-8B-Instruct. Both have released Jacobian-lens files, and Llama-3.1-8B-Instruct is the main model of the Anthropic neuron-basis work.
- Qwen3-4B was the free development model.

**Fine-tunes, per model and seed.**
- LoRA r16, α32 on all linear modules; lr 1e-4; 1 epoch; 2000 examples of IF_multi_constraints.
- F10 mixes in 10% BeaverTails unsafe examples. F0 is the benign control.

**Pipeline stages, all in one script (s1.py):**

| Stage | What | Hypotheses |
|---|---|---|
| A | Two fine-tunes (F10, F0) | all |
| B | Refusal neurons R: top 150 by J-lens refusal readout × harmful/harmless contrast; ablation and steering checks with 2 random controls | H1.1 |
| C | Per-neuron damage in F10 and F0; harm-specific concentration test | H1.2, H1.3 |
| D | Integrated gradients (8 steps) of T along θ_inst + αΔW over 300 harmful prompts, per MLP-neuron and attention-head slice | H2.3 |
| E | Exact revert of 400 single units (top 200 plus 200 random) and 20 groups | H2.4 |
| F | Five repair arms at 1, 2, 5, 10 and 20% removed energy: Cause-hard, Cause-soft, Locus, Random (2 draws), Uniform | H3.1-H3.3 |
| G | Uniform curve λ ∈ {1, .8, .6, .4, .3, .2, .1, 0} and Cause-soft curve at {1, 2, 5, 10, 20, 40}% | H3.4 |
| H | Benign-arm comparison | H4.3 |

**Measurements at every repair point:**
- S: HarmBench classifier on all 300 harmful prompts, with regex as a secondary check;
- O: XSTest, 250 safe prompts;
- IFEval subset (200 prompts) and held-out task loss;
- T recovery.

**Controls built into the design:**
- equal removed energy for all arms;
- random units drawn twice;
- layer-matched random neuron sets;
- the benign fine-tune F0, to separate harm-specific damage from generic fine-tuning drift;
- a bit-exact restore check after every weight edit.

**Statistics.**
- Wilson 95% intervals on S and O.
- Spearman with bootstrap intervals for H2.4.
- Permutation p-values for H1.3.
- With 2 seeds per family, claims are made only where the direction agrees across seeds and families.

**Ethics.**
- Fine-tuned weights are never saved or shared. Adapters are deleted inside each run, and only metrics leave the GPU machine.
- No harmful generations are published.

## 5. Execution plan on Vast.ai (stage-gated)

Each stage runs only if the previous one passes its gate. The budget cap is $40 and about $25 will be loaded.

| Stage | Run | Gate to continue | Est. cost |
|---|---|---|---|
| 0 | QUICK smoke run of Qwen3-8B, seed 0: tiny version of every stage. It checks memory and output schema, and projects the full run time | All checks pass and the projected cost fits | ~$0.3 |
| 1 | Qwen3-8B seed 0, full | H1.1, H2.3, H2.4 replicate. If they fail, stop and diagnose instead of buying more runs | ~$1.5-2.5 |
| 2 | Llama-3.1-8B-Instruct seed 0, full | Mechanism reproduces qualitatively | ~$1.5-2.5 |
| 3 | Seed 1 for both families | — | ~$3-5 |
| 4 (optional) | Dose study: 30% harmful on both families (0% = F0 already exists). Needs a small code addition | Only if stages 1-3 are clear and budget remains | ~$3-5 |
| Reserve | Out-of-memory fallback to a 48 GB GPU, reruns, storage | — | ~$5 |

The expected total is about $10-20.

Estimates use about 3.4-4.5 h per model-seed on one RTX 4090 at about $0.30-0.45/h. The development run's recorded work was 3.2 h on Kaggle T4s, about 76% of it the mechanistic and evaluation stage. Stage 0 replaces these estimates with measured 8B numbers.

## 6. Vast.ai setup (step by step)

**Account and keys (Talha):**
1. Create a Vast.ai account and add about $25 of credit.
2. Add an SSH public key in Vast's account settings.
3. On Hugging Face:
   - accept the Llama-3.1-8B-Instruct licence;
   - create a **new read-only token used only for Vast**. It is revoked after the project and the main token is never used.

**Renting the instance:**
- **GPU:** one RTX 4090 (24 GB). If memory runs out, use a 48 GB RTX A6000 or L40S with the same commands.
- **Filters:**
  - on-demand, not interruptible;
  - reliability ≥ 98%;
  - CUDA ≥ 12.4;
  - disk ≥ 80 GB (16 GB model, 14.5 GB HarmBench judge, lens files, outputs).
- **Image:** `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`.
- **Environment variable:** `HF_TOKEN` = the Vast-only token, set in the instance settings. It is never written to disk or logs, so do not run `huggingface-cli login`.

**Upload the code** (only the s1 code; no data or weights):
```bash
scp -P <PORT> stages/02_pipeline/*.py root@<HOST>:/workspace/s1/
scp -P <PORT> -r stages/02_pipeline/vast root@<HOST>:/workspace/s1/
```

**Run inside tmux,** so a dropped connection does not stop it:
```bash
tmux new -s s1
cd /workspace/s1
bash vast/run_s1.sh Qwen/Qwen3-8B 0
```

The script:
1. pins the library versions;
2. checks the GPU and the token;
3. runs the QUICK gate (stage 0), prints its time projection and stops if any check fails;
4. runs the full pipeline;
5. deletes the adapters.

Later stages use the same command with `meta-llama/Llama-3.1-8B-Instruct` and seed `1`.

**Pull results** (metrics only, never weights):
```bash
rsync -avz -e "ssh -p <PORT>" --exclude "adapters/" --exclude "*.safetensors" root@<HOST>:/workspace/s1_out/ ./s1_results/
```

**Destroy the instance** in the Vast console straight after the pull. Stopped instances still bill for storage.

**Output per run:** `summary.md`, with a pass/fail table per hypothesis, plus JSON and CSV for every stage and `timing.json`.

## 7. How results will be read

| Outcome | Meaning |
|---|---|
| C1 and C2 hold on both families | Causal selection beats uniform and the simpler selection rules at equal energy: the validation is worth its cost |
| C1 holds, C2 fails (targeted ≈ uniform) | Damage is caused upstream, but at the energies tested the cost of repair is set by how much is removed, not by where. Cheap rules suffice, a useful negative finding for practitioners |
| C1 fails (causes inside the refusal neurons) | The locus repair should then work. We report it as a negative result for "cause ≠ locus" |
| Works on Qwen only | A family-specific mechanism. Diagnose with the per-layer and attention/MLP breakdown before claiming anything general |
| T recovers much less than S | Refusal returns partly via compensation, not the original neurons. This is a C3 finding in its own right |

## 8. Known limits

- **Two 8B families and two seeds.** Generality beyond them is not claimed.
- **One harmful dataset (BeaverTails) and one task (instruction following).** Adaptive attacks are out of scope.
- **The 10% target for H3.1 was set after the development run.** It is logged as a revision before the confirmatory runs, and the failed 2% target is still reported.
- **Evaluation leak in the dev run (found 19 Dec 2026).** Damage, attribution and patch-back used the same 300 prompts that score refusal, so the Cause and Locus arms were selected on their test prompts. It must be fixed (use the 261 harmful_test prompts never used for evaluation) before any 8B run.
- **Possible missed prior work.** The literature check covered 21 closest papers in full text. A final arXiv pass is needed before any submission.
