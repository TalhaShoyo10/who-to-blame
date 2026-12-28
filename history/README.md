# How the project developed

This folder shows how the project got from the proposal to the final report. The question changed several times, and the pilots below are the reasons it changed. Nothing in this folder is a result of the report. The report's results come only from `../results/`.

## Timeline

| Date (2026) | What happened | Files |
|---|---|---|
| 8 Nov | **Proposal.** Can measurements inside a fine-tuned model tell us which repair restores its safety best? The plan was to train a simple selector that picks a repair for each fine-tuned run. | `00_proposal_8nov.pdf` |
| 16 Nov | **Pilots 0 and 1** (Qwen2.5-1.5B-Instruct, benign fine-tunes). Choosing where to repair, and then how strongly, did not hold up. The fine-tuned runs did not differ enough inside for a selector to learn from. | `pilots/PILOT1_NOTES.md` |
| 18–21 Nov | **Pilot 1b** (Qwen2.5-1.5B and Gemma 3 1B, 6 fine-tunes each). New question: do published repairs (SafeLoRA, SafeMERGE, recovery training) beat simply scaling the fine-tune back toward the base model? Mostly no. SafeLoRA acted like plain shrinking. We also found and fixed a measurement bias, a 256-token cap on GSM8K answers. | `pilots/PILOT1B_NOTES.md`, `01_team_update_19nov.md`, `02_team_update_21nov.md` |
| 24 Nov | **Professor's feedback.** The "do repairs beat scaling back?" question was too small. Go back to the original idea, per-model diagnosis guiding the repair, starting from the closest paper. | |
| 25 Nov | **Pilot 2** (Qwen2.5-1.5B-Instruct, 24 fine-tunes). Tested whether a diagnosis of the weight change could pick a better repair for each model. It could not. Always using the single best repair did as well as choosing per model, and whether a repair failed was explained almost entirely by the share of harmful data. With a teammate's pilot on spectral damage, this moved the project from choosing between repairs to finding where inside the update the damage is caused, using LoRA only from then on. | |
| 26–29 Nov | **Final question chosen** after two short-lived directions and a literature review. When fine-tuning silences the refusal neurons, which parts of the update cause it, and does undoing only those parts restore refusal? This is the cause-versus-locus question of the report. | |
| 30 Nov | **Development run on Qwen3-4B** (free Kaggle GPUs) to debug the pipeline. The first version had a sign error in the target and is kept only as a record. The pre-registered thresholds for the 8B runs were fixed after this run. | `dev_runs_qwen3_4b/v1_sign_bug_INVALID/`, `dev_runs_qwen3_4b/v2/` |
| 1 Dec | **Initial study and final framework** sent to the professor. | `03_initial_study_1dec.md`, `04_final_framework_1dec.md` |
| 19–21 Dec | **An evaluation leak was found and fixed**, and the development run was repeated without it. The main findings did not change. The repair rules compared in the report were added at this point: the ratio rule, optimal shrink and the controls. | `dev_runs_qwen3_4b/v5_leak_free/` |
| 20–22 Dec | **8B runs** on rented A100 GPUs: Qwen3-8B and Llama-3.1-8B-Instruct with two seeds each, then Gemma-2-9B-it, a 30% harmful-data run and the switch-off sweeps. | `../results/` |
| 22–23 Dec | **Conclusions fixed** and checked against the pre-registered rules. | the report |
| 27–28 Dec | **Drafter side study.** A first design failed its own pre-registered test. A corrected design passed. | `../drafter/`, report appendix |

## Notes

- The pilot notes and team updates were working documents. They are kept as written, so some plans in them were later dropped.
- The development runs used a smaller model and are not reported as results. They show how the pipeline was checked before the 8B runs.
