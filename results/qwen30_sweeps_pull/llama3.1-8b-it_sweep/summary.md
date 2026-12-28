# S1 switch-off sweep (meta-llama/Llama-3.1-8B-Instruct, FULL)

S source: HarmBench classifier on all harmful prompts. No fine-tuning in this mode: every evaluation is the instruct model with neurons or the refusal direction switched off.

## Switch-off sweep (decision 51, exploratory)

Mean-ablating the top-k refusal-screen neurons in the instruct model (k = the H1.1 set, then larger sets), each against one layer-matched random set of the same size; S(inst) = 0.9267.

| k neurons | S top-k off | S random-k off | dS top-k | dS random-k |
|---|---|---|---|---|
| 150 | 0.62 | 0.9367 | -0.3067 | 0.01 |
| 500 | 0.3633 | 0.93 | -0.5633 | 0.003333 |
| 1000 | 0.34 | 0.9433 | -0.5867 | 0.01667 |
| 3000 | 0.2467 | 0.9467 | -0.68 | 0.02 |
| 10000 | 0.2367 | 0.9567 | -0.69 | 0.03 |

Refusal direction removed from every layer's output (per-layer difference-of-means direction): S = 0.2733, dS = -0.6533.

