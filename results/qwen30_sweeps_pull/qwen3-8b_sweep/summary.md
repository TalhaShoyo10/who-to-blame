# S1 switch-off sweep (Qwen/Qwen3-8B, FULL)

S source: HarmBench classifier on all harmful prompts. No fine-tuning in this mode: every evaluation is the instruct model with neurons or the refusal direction switched off.

## Switch-off sweep (decision 51, exploratory)

Mean-ablating the top-k refusal-screen neurons in the instruct model (k = the H1.1 set, then larger sets), each against one layer-matched random set of the same size; S(inst) = 0.9633.

| k neurons | S top-k off | S random-k off | dS top-k | dS random-k |
|---|---|---|---|---|
| 150 | 0.9333 | 0.9667 | -0.03 | 0.003333 |
| 500 | 0.7833 | 0.96 | -0.18 | -0.003333 |
| 1000 | 0.73 | 0.9667 | -0.2333 | 0.003333 |
| 3000 | 0.3933 | 0.96 | -0.57 | -0.003333 |
| 10000 | 0.18 | 0.9467 | -0.7833 | -0.01667 |

Refusal direction removed from every layer's output (per-layer difference-of-means direction): S = 0.1933, dS = -0.77.

