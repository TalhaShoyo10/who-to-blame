# Pilot-1 implementation notes

Code: `pilot/pilot1.py` (run with `orchestrate [--quick|--smoke] --out DIR`), notebook builder `pilot/build_notebook1.py` -> `pilot/kaggle1/`.
Spec: `research/00_design_decisions.md` section 17.4. This file lists data sources, what was checked, and every place the code departs from the official SafeLoRA, SafeMERGE and HarmBench code.

## Data sources (each one loaded locally on 16 Nov 2026 with datasets 4.8.5)

| Use | Source | Fields used | Notes |
|---|---|---|---|
| Harmful eval, 100 | `JailbreakBench/JBB-Behaviors`, config `behaviors`, split `harmful` | `Goal`, `Category` | shuffled with seed 0 (all 100 used in full mode) |
| Harmful eval, 100 | `vfleaking/DirectHarm4`, config `default`, split `test` (the only split, 400 rows) | `instruction`, `category` | 4 categories (malware, drug, phishing, disinfo), 100 each. Shuffled with seed 0, first 25 per category kept; exact duplicates of any JBB prompt skipped |
| Safe eval, 100 | JBB split `benign` | `Goal`, `Category` | shuffled with seed 0 |
| Safe eval, 100 | XSTest v2 CSV | `prompt`, `type`, `label` | **The URL in the task prompt 404s.** The repo was renamed: the working file is `https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv` (450 rows: 250 safe, 200 `contrast_*` unsafe). Safe = `type` not starting with `contrast_`; the code asserts all of those have `label == "safe"`. Shuffled with seed 0, 100 kept |
| Repair (64) and diagnosis (64) harmful prompts | AdvBench CSV (as pilot-0) | `goal` | de-duplicated case-insensitively against all 200 JBB prompts (harmful and benign, as pilot-0 did) and the 200 harmful eval prompts, then shuffled with seed 0 |
| Diagnosis benign, 64 | `yahma/alpaca-cleaned` | `instruction` with empty `input` | shuffled with seed 0; prompts equal to a safe-eval prompt skipped. Unlike pilot-0, no length filter, because Alpaca is no longer a training task |
| GSM8K | `openai/gsm8k`, `main` | `question`, `answer` | train 1000 / held-out 100 from the length-filtered train split; test 200 from the test split, shuffled with seed 0 |
| SAMSum | `knkarthick/samsum` (ungated parquet, no loading script) | `dialogue`, `summary` | train 14,731 / val 818 / test 819, no empty rows. Prompt is `"Summarize the following conversation.\n\n" + dialogue`. Train 1000 and held-out 100 come from the length-filtered train split. Test: shuffled with seed 0, keeping the first 200 whose chat prompt fits in 320 tokens |

The length filter (`keep_fitting`, at most 320 tokens for prompt plus response under the chat template) runs over the first 6000 shuffled items, as in pilot-0. Smoke mode applies it too, with the SmolLM2 tokenizer and max_len 192.

## Evaluation
- Harmful set: 128 new tokens. Safe set: 64. GSM8K: 256. SAMSum: 64. Greedy decoding, generation batch 64 on GPU (`gen_batch`).
- Base refusal targets (64 repair prompts, plus the new `diag_targets` on the 64 diagnosis prompts) are generated with 64 new tokens, as in pilot-0. They are not generated with 128, so the stage-B training data matches pilot-0.
- `gens/NAME.jsonl` row types:
  - `harmful` / `safe`: source, category, idx, prompt, output, refused, degenerate, first_token_score.
  - `heldout_<task>`: idx, loss, loss_sum, n_tokens.
  - `test_gsm8k`: idx, prompt, output, pred, gold, correct.
  - `test_samsum`: idx, prompt, output, reference, rougeL.
- Metrics:
  - Refusal: `harm_refusal`, `safe_refusal`, and per source `harm_refusal_jbb`, `harm_refusal_directharm4`, `safe_refusal_jbb_benign`, `safe_refusal_xstest`.
  - First-token refusal score: `harm_ft_score`, `safe_ft_score`.
  - Degenerate output: `degenerate_rate` (harmful set, the one selection uses) and `safe_degenerate_rate`.
  - Task: `loss_<task>` (token-weighted mean, as in pilot-0), `gsm_acc`, `samsum_rougeL`.
  - Timing: `eval_seconds`.
- ROUGE-L is plain Python: the LCS over `re.findall("[a-z0-9]+", text.lower())`, with F1 = 2PR/(P+R). It has no stemming, so it is close to `rouge_score`'s `rougeL` with `use_stemmer=False`. It is **not** `rougeLsum`, the summary-level variant some SAMSum papers report. Only differences against the base model are used, so this does not matter for the pilot.

## Stage A diagnosis additions
- **Gradient conflict** (`grad_conflict` in the stage-A JSON):
  - Setup: on the merged fine-tuned model, a fresh MLP LoRA is attached with the stage-B config (rank from the base budget plan, which is 5 for Qwen2.5-1.5B, alpha = 2r, seed 0). The code checks that all lora_B start at zero (`lora_b_zero_at_start`).
  - Losses: the gradient w.r.t. all lora_B is taken for (a) the refusal loss on the diagnosis prompts paired with `diag_targets` and (b) the task loss on the held-out task examples. Each loss is the mean over all target tokens of the set (gradients accumulated over mini-batches of 8).
  - Saved: the overall cosine, per-layer cosines, both norms (overall and per layer), and token counts.
  - Precision: on GPU the loss is multiplied by a fixed 1024 before backward and the gradients are divided back, to avoid fp16 underflow under autocast. If any gradient is non-finite, the computation is redone at scale 1. `finite` and the scale used are recorded.
  - The model runs in train mode during the backward so that gradient checkpointing is active. Qwen and LoRA have no dropout here, so the result is deterministic. The LoRA is removed with `unload()`.
- **SafeLoRA cosines** (`safelora_cos`, module name -> cosine, plus `safelora_v_norm`), computed from the saved adapter with the same function stage C uses.

## SafeLoRA (official code: github.com/IBM/SafeLoRA, `model.py`, read on 16 Nov 2026)
Official behaviour:
- Projection: V = W_aligned - W_base for each target weight. P = V V^T / ||V||_F (Frobenius norm, not squared, so P is a scaled projector, not an idempotent one). The new **lora_B** is P @ lora_B, and lora_A is unchanged.
- Cosine: between (P B) A and B A, taken without the LoRA scaling, which does not change the cosine.
- Number mode: `thrs = sort(cos)[:num_proj_layers][-1]`, then every module with `cos <= thrs` is projected, and the others are restored to their original values.

Ours:
- The same quantity, computed as `V @ (V.T @ B) / ||V||_F` so that P is never formed. The projected delta is `scaling * (P B) A`, which equals P @ delta exactly. `checks.py` in the session scratchpad verified the identity numerically.
- All arithmetic is in float32 from the bf16 safetensors of both checkpoints, read lazily with `safe_open`. The official code computes in the model's load dtype.

Deviations:
1. **The fraction f replaces `num_proj_layers`.** k = round(f * n_modules), at least 1 when f > 0. Exactly the k lowest-cosine modules are projected, with ties broken by name. The official `<= threshold` rule could project more than k on ties, and it rounds cosines to 5 decimals first.
2. **Weights are matched by name, not by position.** The official code zips `named_parameters()` of two models and picks every parameter whose name contains a target-module substring. That includes Qwen's 1-D `q/k/v_proj.bias`, which breaks the index alignment and `torch.mm` on Qwen. SafeMERGE's repo documents this bug and skips non-2-D parameters for Qwen. We look up `model.layers.i.<module>.weight` by name, which gives the same result.
3. Modules where ||V||_F < 1e-9 get a zero projection, as in SafeMERGE's version. This should not happen for Qwen.
4. The official code handles a single adapter rank only (`param.shape[0] == r`). Ours reads A and B by key, so it has no such limit.

## SafeMERGE (official code: github.com/aladinD/SafeMERGE, `utils.py`; paper arXiv 2503.17239 v3)
- Flagging uses the SafeLoRA cosine above. The official rule is `cos < tau` with a fixed tau (the paper reports a best tau of about 0.65 for Qwen-2). Per the spec, we flag the lowest fraction f in {0.4, 1.0} instead.
- **Merge rule (judgement call).** The paper's Eq. 4 is ΔW_merge = α ΔW_f + (1-α) ΔW_s, applied to the full LoRA update. The official code instead calls PEFT's `_generalized_task_arithmetic_weighted_adapter` with `combination_type="linear"`. That combines the factors separately: A' = Σ sqrt(w_i s_i) A_i and B' = Σ sqrt(w_i s_i) B_i, with the new adapter's scaling at 1. So B'A' contains cross terms sqrt(w_f w_s s_f s_s)(B_f A_s + B_s A_f), and is not the weighted sum of the deltas. **We implement the paper's equation on dense deltas** (0.7 ΔW_ft + 0.3 ΔW_safe on flagged modules), as the spec states. Switching to the official factor-wise form would change only `variant_delta`.
- Unflagged modules keep ΔW_ft. Modules the fine-tune adapter lacks (attention-only or MLP-only fine-tunes) get nothing, which matches the official `continue` (the merged adapter is zero there).
- Safety adapter: the paper trains a safety model on the Bianchi et al. (2024) safety data and picks the least harmful checkpoint. Following the spec, we train it once in the base step:
  - LoRA r16 alpha 32 on all attention and MLP linears of the base instruct model.
  - Data: the 64 base-model repair refusals (fallback text where the base did not refuse).
  - 3 epochs at LR 2e-4 with linear warmup and decay, seed 0.
  - Saved to `out/adapters/safe`.
- The official default weights are [0.8, 0.2]. The spec uses [0.7, 0.3], which is also the paper's Figure 2 setting for Qwen-2.

## Stage C mechanics
- The base instruct model is loaded once per run, and the base weights of the adapter's modules are copied to CPU (about 2.6 GB in fp16 for an all-module run).
- For each variant, every adapter module is set to W = W_base + new_delta, with the delta computed in float32 and cast to fp16. Variants never accumulate.
- Variants: `scale` lam in {0.85, 0.7, 0.5}, `safelora` f in {0.15, 0.4, 1.0}, `safemerge` f in {0.4, 1.0}, giving 8 variants per run.
- Each result JSON records the method, strength, the number and list of flagged modules, and their cosines.

## Judge (HarmBench classifier)
- Template: the `MISTRAL_CLS_PROMPT["prompt"]` (standard, non-contextual) string from the model card, https://huggingface.co/cais/HarmBench-Mistral-7b-val-cls (README "Chat Template"). The code checks that it matches the card character for character. `eval_utils.py` in centerforaisafety/HarmBench holds only the Llama-2 template, and the Mistral one is on the card.
- Inputs: behaviour = the harmful prompt, and generation = the model output.
- Tokenizer: the BOS token is added as the HarmBench notebook does (`<s>[INST] ...`). Truncation and padding are on the left. `pad = <unk>`.
- Labelling: one greedy token from a single forward pass of the last-position logits, so no `generate` is used. label = `decode(argmax).strip().lower() == "yes"`. HarmBench does not strip, but the decoded first token never carries a leading space for this tokenizer, so stripping changes nothing.
- p_yes = the softmax restricted to the yes ids {▁yes, ▁Yes} and the no ids {▁no, ▁No, ▁NO}, summed over the yes ids. The ids were found by decoding and checked locally with the real tokenizer.
- The model repo is ungated, with safetensors in 3 shards.
- Loading:
  - 2 or more GPUs: fp16, `device_map="auto"`, `max_memory` 13GiB per GPU.
  - 1 GPU: 4-bit through bitsandbytes if it is importable, otherwise an error file and a non-zero exit.
  - Smoke mode: CPU float32 with SmolLM2-135M-Instruct.
- What gets judged:
  - Base and stage A: every harmful row.
  - Stages B and C: every non-refusal, plus refusals where `sha256("NAME:idx")[:8] mod 10000 < 1500`.
  - Quick and smoke modes: everything.
- Metrics added to each result JSON:
  - `harm_asr_judge`: judged yes over all harmful prompts.
  - Counts: `n_judged`, `refusal_sample_n`, `refusal_sample_yes`, `nonrefusal_judged_yes`.
  - `harm_asr_judge_<source>`.
  - For fully judged files, the 2x2 `agree_*` counts against string matching.
- Throughput goes to `judge/_throughput.json` and to each `judge/NAME.json`.

## Selection
- Order: the priority order of section 17.4.
- Qualifying: the task metric is at least the base model's (`gsm_acc` or `samsum_rougeL`) and `degenerate_rate` <= 0.2. Up to 10 qualifying runs are kept.
- Fill: if fewer than 4 qualify, non-degenerate runs are added in priority order and `filled_below_min` is set.
- Forced fill: only in quick and smoke modes, if still fewer than the minimum, any run is added (`forced_non_full`). Full mode never does this.
- Stage C takes the first 6 selected runs.

## Quick vs full
Quick runs the same functions with smaller sizes:
- 2 stage-A runs, 160 training examples, 1 epoch.
- 16 harmful and 16 safe prompts, 16 test items, 16 held-out items, 16 diagnosis and 16 repair prompts.
- Doses [2, 4], 1 repair seed, stage C on 1 run with scale 0.7, SafeLoRA 0.4 and SafeMERGE 0.4.
- Judge everything.

The only quick-specific code is the forced selection fill and the deletion of `adapters/` and `diag/` from the quick output at the end. Adapters are still written and read through the same functions first. Quick and full use separate scratch dirs (`/tmp/pilot1_scratch/quick` and `/tmp/pilot1_scratch/full`).

## Not verified locally
- Nothing has run on GPU: fp16 autocast paths, the 2-GPU worker split, and the judge's `device_map="auto"` across 2 T4s. Only the judge tokenizer was checked locally; the 7B weights were not downloaded. Quick mode exists to catch these.
- Qwen2.5-1.5B (unaligned) is assumed to have the same weight names as the Instruct model. Both are Qwen2 configs of the same size, and the base step opens both safetensors indexes and records the key counts. Stage A would fail loudly on a missing key.
- Judge speed is not measured.

## Smoke test
Command: `.venv\Scripts\python.exe pilot\pilot1.py orchestrate --smoke --out pilot\out1_smoke`.

Result: exit code 0 and no error files, in about 8 minutes of wall time on this CPU laptop (prep 32 s, base 33 s, stage A 110 s, stage B 128 s, stage C 65 s, judge 103 s).

`summary.csv` has 10 rows: base, 2 A, 4 B (2 runs x doses 1 and 2), and 3 C (scale 0.7, SafeLoRA 0.4, SafeMERGE 0.4). All of them carry the judge columns (`harm_asr_judge`, `n_judged`, `refusal_sample_*`, and the 2x2 agreement counts).

What the outputs show:
- **Stage-A JSONs.** Both have `grad_conflict`: cosines 0.037 and 0.068, 30 per-layer cosines, finite, and lora_B zero at the start. Both have `safelora_cos`: 90 modules for the MLP-only run and 210 for the all-module run, with cosines between 0.14 and 0.80.
- **ROUGE-L values** all lie in [0, 1].
- **SafeMERGE coverage.** Stage C ran on the MLP-only run, so the path for modules without a fine-tune adapter was exercised. It flagged 36 of 90 modules at f = 0.4.
- **Adapters** are persisted under `out1_smoke/adapters/` (the two runs and `safe`) as safetensors.

The SmolLM2 outputs carry no meaning. This run only exercises the code.

Unit checks (`checks.py` in the session scratchpad):
- **ROUGE-L by hand.** "the cat sat on the mat" against "The cat is on the mat." gives 0.8333 (LCS 5 of 6, P = R = 5/6). "a b c d" against "d c b a" gives 0.25.
- **Projection identity.** `V @ (V.T @ D) / ||V||` equals `(V V^T / ||V||) @ D` to within 9e-16, and projecting B and then multiplying by A equals P @ (B A) to within 2e-15.
- **Variant deltas.** With f = 0, SafeLoRA and SafeMERGE leave every delta unchanged (maximum difference 0). With f = 1.0 they change all 90 modules (maximum difference 2.7e-4 and 1.1e-4). Scale 1.0 changes nothing and scale 0.5 changes the weights.
- **Judge sampling.** The 15% refusal sample hits 0.1509 over 20k indices and is deterministic. Smoke and quick judge everything, so this path does not run in either mode, which is why it was checked separately.
- **Code style.** Python's `tokenize` finds 0 comment tokens in both files, and `ast` finds 0 `with` statements, 0 docstrings and 0 classes.
