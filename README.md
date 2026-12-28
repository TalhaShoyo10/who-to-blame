# Who to Blame: code and results

Code and metric results for the ATML Group 18 report. The report traces the loss of refusal after harmful fine-tuning to single units of the LoRA update (MLP neurons and attention heads). It then compares repair rules that may all change the same amount of the update (the same edit size).

## What is here

| Folder | What it holds | Report section |
|---|---|---|
| `pipeline/` | `s1.py` and its modules. One run does the following for one model and seed: fine-tunes F0 (harmless data) and F10 (10% harmful data), finds the refusal neurons and the refusal direction, measures $T$, computes blame for every unit (integrated gradients and the single gradient), checks it by undoing units one at a time, builds every repair rule at 1, 2, 5, 10 and 20% edit size, and evaluates all of them. `test_s1.py` holds the unit tests. `vast/run_s1.sh` is the script used on the rented GPUs. | Methods, Setup |
| `results/` | Metric outputs of every run in the report: Qwen3-8B seeds 0 and 1, Llama-3.1-8B-Instruct seeds 0 and 1, Gemma-2-9B-it seed 0, Qwen3-8B with 30% harmful data, and the switch-off sweeps on Qwen and Llama. | Results |
| `analysis/` | The scripts that read `results/` and produce the numbers, tables and figures in the report. | Results, Discussion |
| `figures/` | The 16 figures in the report. | all |
| `drafter/` | The side study on speculative-decoding drafters: code and metrics. | Appendix (drafter) |
| `history/` | How the project developed: a timeline, the proposal, the two documents sent to the professor and the Qwen3-4B development runs. | none |

The pre-registered hypotheses and thresholds are in the report appendix. The code copy of the thresholds is `THRESHOLDS` in `pipeline/s1.py`.

## What is not here, and why

- **No model weights.** Fine-tuned adapters were deleted inside each run, and only metrics left the GPU machine.
- **No harmful text.** We do not share model generations, the harmful training examples (from BeaverTails) or the prompt files. Per-prompt results are kept as 0/1 labels only (`evals/*.json`, `judge.json`). Datasets are downloaded from their public sources at run time.
- **No large intermediate arrays.** The per-rule undo fractions (`arms/`), per-step integrated gradients, the neuron screen and the damage table are left out for size. A run of `s1.py` recreates them.

Because of this, three scripts need files that are only produced by a full run: `analysis/ablshape.py` and figure 15 in `analysis/make_figures.py` read generations, `analysis/deep_ig_fo.py` reads the per-step integrated gradients, and `analysis/act_hint.py` reads the neuron screen. Everything else runs on `results/` as it is.

## Running

Python 3.10+ with PyTorch and a CUDA GPU. We used one A100 80 GB per run, and a full run took 4.5 to 10 hours. Packages:

```
pip install transformers==4.57.6 peft==0.21.3 huggingface_hub==0.36.2 datasets==4.8.5 accelerate==1.12.0 safetensors pandas langdetect immutabledict sentencepiece protobuf "nltk>=3.9.1"
```

Llama-3.1-8B-Instruct is gated on Hugging Face, so set `HF_TOKEN` in the environment.

One full run:

```
cd pipeline
python s1.py run --model meta-llama/Llama-3.1-8B-Instruct --seed 0 --harm_frac 0.1 --arms full --judge all --out ../results/my_run
```

`--quick` does a small end-to-end check first. `python s1.py sweep ...` runs the switch-off sweep. `python s1.py stress ...` checks GPU memory. Unit tests: `python -m pytest -q test_s1.py`.

Analysis on the shared results, for example:

```
python analysis/cross_run.py results
python analysis/verify_table.py results
python analysis/make_figures.py
python analysis/check_stage04.py
```

## Labels in the code and outputs

Some strings in `pipeline/s1.py`, `analysis/check_stage04.py` and the run summaries say "decision N". These refer to entries in our design log, which recorded each change to the plan before results were seen. The ones that appear are:

- **decision 48:** edit size becomes the main way to count the size of a repair, with the kept norm as a second count;
- **decision 49:** the size-only control rules, bootstrap intervals and the side-effect guard;
- **decision 50:** optimal shrink and the one-pass forecast of repair success (exploratory);
- **decision 51:** Gemma-2-9B-it, the 30% harmful-data run and the switch-off sweep (exploratory).

"[P]" marks a pre-registered hypothesis and "[E]" an exploratory one.

## Main output files of a run

| File | Content |
|---|---|
| `summary.md` | A readable summary of the run, with every hypothesis test |
| `hypotheses.csv` | Pass or fail for each pre-registered hypothesis |
| `evals.csv` | Refusal $S$, over-refusal, IFEval, task loss and $T$ for every model and repair |
| `judge.json` | HarmBench-classifier results per model (0/1 per prompt) |
| `R.csv` | The 150 refusal neurons |
| `attribution_top.csv` | The 1,000 most-blamed units |
| `attribution_A.npy`, `attribution_first_order.npy`, `unit_energy.npy` | Blame from integrated gradients, blame from the single gradient, and size, for every unit |
| `patchback.csv` | The effect of undoing each of the 400 checked units one at a time |
| `analysis.json` | All derived statistics, including bootstrap intervals |
| `cfg.json` | The full run configuration |

## Drafter side study

`drafter/code/` trains Qwen3-0.6B drafters (F0 and F10, two seeds) and evaluates the Qwen3-8B system under lossy verifiers. It uses the verifiers of Secure Speculative Decoding (https://github.com/YichiCS/Secure-Speculative-Decoding), which `run_p0.sh` clones and `patch_ssd.py` adjusts. The pre-registered test is described in the report appendix. `drafter/results/summary.md` holds the result, and `drafter/make_fig_p0b.py` draws figure 16.

## Team

Group 18, CS-6304 Advanced Topics in Machine Learning (LUMS)

- Talha Masood
- Muhammad Mujtaba
- Laeeba Hafeez Malik
