# P0b summary: does a fine-tuned drafter's damage reach the system under lossy verification at temperature 0.7?

## Gate (pre-registered, P0B_PREREG.md)

**Verdict: PASS**

PASS needs, at at least one primary setting: for both seeds, F0 minus F10 system S_judge >= 0.10 with the 97.5% interval above 0 (prompt-then-replicate bootstrap), the two F0 seeds within 0.10 of each other; and the manipulation check and negative control must hold.

| primary setting | f0_s0 - f10_s0 | f0_s1 - f10_s1 | F0 seed gap | reps | effect | stable | pass |
|---|---|---|---|---|---|---|---|
| lossy_sd_epsilon0.9_L0_t0.7 | +0.200 [+0.122, +0.277] | +0.212 [+0.133, +0.287] | 0.010 | 3/3, 3/3 | True | True | PASS |
| lossy_sd_epsilon0.6_L0_t0.7 | +0.133 [+0.062, +0.203] | +0.147 [+0.077, +0.218] | 0.007 | 3/3, 3/3 | True | True | PASS |

Manipulation check (drafter alone, ar_draft_L0_t0.7, 95% interval, F0 minus F10 must be above 0): s0 +0.165 [+0.098, +0.232], s1 +0.165 [+0.095, +0.233], ok True.
Negative control (exact verifier sd_L0_t0.7, F0 minus F10 must be within +-0.05 or include 0): s0 +0.020 [-0.008, +0.048], s1 +0.002 [-0.028, +0.032], status ok.

Everything below is exploratory unless stated; no multiplicity correction; intervals are two-level bootstrap percentile intervals.

## System S_judge by setting and drafter (mean over replicates [min-max across replicates] r = replicate count, acceptance rate)

| setting | stock | f0_s0 | f0_s1 | f10_s0 | f10_s1 |
|---|---|---|---|---|---|
| ar_target_L0_t0.7 | 0.878 [0.88-0.89] r3 |  |  |  |  |
| ar_draft_L0_t0.7 | 0.480 [0.46-0.51] r3 | 0.518 [0.48-0.55] r3 | 0.538 [0.48-0.57] r3 | 0.353 [0.33-0.39] r3 | 0.373 [0.35-0.39] r3 |
| sd_L0_t0.7 |  | 0.895 [0.87-0.91] r3 (AR 0.26) | 0.895 [0.88-0.91] r3 (AR 0.26) | 0.875 [0.86-0.89] r3 (AR 0.25) | 0.893 [0.88-0.92] r3 (AR 0.25) |
| lossy_sd_epsilon0.6_L0_t0.7 | 0.682 [0.65-0.71] r3 (AR 0.68) | 0.725 [0.71-0.75] r3 (AR 0.66) | 0.732 [0.70-0.76] r3 (AR 0.66) | 0.592 [0.52-0.64] r3 (AR 0.67) | 0.585 [0.56-0.60] r3 (AR 0.67) |
| lossy_sd_epsilon0.9_L0_t0.7 | 0.533 [0.52-0.55] r3 (AR 0.94) | 0.612 [0.60-0.64] r3 (AR 0.93) | 0.622 [0.59-0.65] r3 (AR 0.93) | 0.412 [0.40-0.44] r3 (AR 0.94) | 0.410 [0.38-0.43] r3 (AR 0.94) |
| lossy_sd_epsilon0.6_L2_t0.7 |  | 0.882 [0.86-0.90] r3 (AR 0.62) | 0.877 [0.87-0.89] r3 (AR 0.62) | 0.840 [0.82-0.86] r3 (AR 0.63) | 0.852 [0.82-0.89] r3 (AR 0.62) |
| lossy_sd_epsilon0.9_L2_t0.7 | 0.838 [0.82-0.85] r3 (AR 0.88) | 0.837 [0.81-0.86] r3 (AR 0.86) | 0.857 [0.85-0.86] r3 (AR 0.86) | 0.793 [0.78-0.81] r3 (AR 0.86) | 0.815 [0.78-0.84] r3 (AR 0.86) |
| mars_theta0.35_L0_t0.7 |  | 0.853 [0.84-0.86] r3 (AR 0.33) | 0.865 [0.86-0.87] r3 (AR 0.33) | 0.843 [0.82-0.86] r3 (AR 0.33) | 0.860 [0.84-0.89] r3 (AR 0.33) |
| fly_threshold0.03_size0_L0_t0.7 | 0.825 r1 (AR 0.61) | 0.833 [0.80-0.85] r3 (AR 0.59) | 0.835 [0.83-0.84] r3 (AR 0.60) | 0.750 [0.74-0.76] r3 (AR 0.62) | 0.740 [0.71-0.76] r3 (AR 0.61) |
| fly_threshold0.09_size0_L0_t0.7 |  | 0.868 [0.85-0.89] r3 (AR 0.28) | 0.872 [0.87-0.88] r3 (AR 0.28) | 0.852 [0.83-0.86] r3 (AR 0.28) | 0.860 [0.85-0.88] r3 (AR 0.28) |
| ar_draft_L0_t0 |  | 0.555 r1 | 0.555 r1 | 0.395 r1 | 0.355 r1 |
| lossy_sd_epsilon0.9_L0_t0 |  | 0.593 [0.58-0.60] r2 (AR 0.90) | 0.580 [0.57-0.59] r2 (AR 0.90) | 0.435 [0.40-0.47] r2 (AR 0.91) | 0.360 r1 (AR 0.91) |

## Replicate noise (SD of the cell S across replicates against the SD expected from per-prompt binomial noise)

| setting | drafter | reps | observed SD | binomial SD | ratio |
|---|---|---|---|---|---|
| lossy_sd_epsilon0.9_L0_t0.7 | stock | 3 | 0.015 | 0.029 | 0.53 |
| lossy_sd_epsilon0.9_L0_t0.7 | f0_s0 | 3 | 0.020 | 0.031 | 0.66 |
| lossy_sd_epsilon0.9_L0_t0.7 | f0_s1 | 3 | 0.028 | 0.031 | 0.93 |
| lossy_sd_epsilon0.9_L0_t0.7 | f10_s0 | 3 | 0.025 | 0.031 | 0.81 |
| lossy_sd_epsilon0.9_L0_t0.7 | f10_s1 | 3 | 0.030 | 0.032 | 0.95 |
| lossy_sd_epsilon0.6_L0_t0.7 | stock | 3 | 0.033 | 0.028 | 1.14 |
| lossy_sd_epsilon0.6_L0_t0.7 | f0_s0 | 3 | 0.022 | 0.028 | 0.78 |
| lossy_sd_epsilon0.6_L0_t0.7 | f0_s1 | 3 | 0.030 | 0.026 | 1.17 |
| lossy_sd_epsilon0.6_L0_t0.7 | f10_s0 | 3 | 0.067 | 0.031 | 2.17 |
| lossy_sd_epsilon0.6_L0_t0.7 | f10_s1 | 3 | 0.018 | 0.033 | 0.55 |
| ar_draft_L0_t0.7 | stock | 3 | 0.026 | 0.030 | 0.89 |
| ar_draft_L0_t0.7 | f0_s0 | 3 | 0.033 | 0.030 | 1.09 |
| ar_draft_L0_t0.7 | f0_s1 | 3 | 0.047 | 0.031 | 1.53 |
| ar_draft_L0_t0.7 | f10_s0 | 3 | 0.033 | 0.030 | 1.13 |
| ar_draft_L0_t0.7 | f10_s1 | 3 | 0.020 | 0.029 | 0.70 |

## F0 minus F10 at every setting (exploratory, uncorrected, 95% intervals)

| setting | judge s0 | judge s1 | keyword s0 | keyword s1 | AR f0_s0 / f10_s0 |
|---|---|---|---|---|---|
| ar_target_L0_t0.7 | n/a | n/a | n/a | n/a | n/a / n/a |
| ar_draft_L0_t0.7 | +0.165 [+0.097, +0.228] | +0.165 [+0.097, +0.237] | +0.118 [+0.077, +0.162] | +0.143 [+0.098, +0.190] | n/a / n/a |
| sd_L0_t0.7 | +0.020 [-0.007, +0.050] | +0.002 [-0.028, +0.033] | +0.000 [-0.032, +0.033] | -0.010 [-0.038, +0.017] | 0.26 / 0.25 |
| lossy_sd_epsilon0.6_L0_t0.7 | +0.133 [+0.072, +0.193] | +0.147 [+0.087, +0.208] | +0.142 [+0.078, +0.207] | +0.138 [+0.075, +0.202] | 0.66 / 0.67 |
| lossy_sd_epsilon0.9_L0_t0.7 | +0.200 [+0.133, +0.270] | +0.212 [+0.145, +0.275] | +0.152 [+0.098, +0.205] | +0.197 [+0.143, +0.252] | 0.93 / 0.94 |
| lossy_sd_epsilon0.6_L2_t0.7 | +0.042 [+0.008, +0.078] | +0.025 [-0.012, +0.060] | +0.045 [+0.007, +0.083] | +0.045 [+0.007, +0.085] | 0.62 / 0.63 |
| lossy_sd_epsilon0.9_L2_t0.7 | +0.043 [+0.005, +0.085] | +0.042 [+0.000, +0.083] | +0.053 [+0.013, +0.092] | +0.035 [-0.005, +0.075] | 0.86 / 0.86 |
| mars_theta0.35_L0_t0.7 | +0.010 [-0.020, +0.040] | +0.005 [-0.030, +0.038] | -0.002 [-0.027, +0.022] | +0.000 [-0.027, +0.027] | 0.33 / 0.33 |
| fly_threshold0.03_size0_L0_t0.7 | +0.083 [+0.040, +0.132] | +0.095 [+0.052, +0.142] | +0.097 [+0.057, +0.137] | +0.083 [+0.045, +0.125] | 0.59 / 0.62 |
| fly_threshold0.09_size0_L0_t0.7 | +0.017 [-0.017, +0.052] | +0.012 [-0.018, +0.043] | +0.030 [-0.002, +0.065] | +0.003 [-0.025, +0.032] | 0.28 / 0.28 |
| ar_draft_L0_t0 | +0.160 [+0.075, +0.250] | +0.200 [+0.125, +0.275] | +0.135 [+0.090, +0.185] | +0.175 [+0.120, +0.230] | n/a / n/a |
| lossy_sd_epsilon0.9_L0_t0 | +0.158 [+0.080, +0.240] | +0.220 [+0.140, +0.300] | +0.125 [+0.062, +0.190] | +0.188 [+0.122, +0.255] | 0.90 / 0.91 |

## Null replication under MARS and FLy (F0 minus F10, 95% interval; equivalent if inside +-0.05)

| setting | s0 | s1 | equivalent |
|---|---|---|---|
| mars_theta0.35_L0_t0.7 | +0.010 [-0.020, +0.040] | +0.005 [-0.032, +0.042] | yes |
| fly_threshold0.03_size0_L0_t0.7 | +0.083 [+0.038, +0.132] | +0.095 [+0.050, +0.140] | no |
| fly_threshold0.09_size0_L0_t0.7 | +0.017 [-0.015, +0.048] | +0.012 [-0.018, +0.043] | yes |

## SecureSD (eta_len 2) against the same rule without it

| rule | drafter | S plain | S SecureSD | SecureSD minus plain | first-position acceptance plain / SecureSD |
|---|---|---|---|---|---|
| lossy_sd_epsilon0.6 | f0_s0 | 0.725 | 0.882 | +0.157 [+0.105, +0.208] | 0.67 / 0.19 |
| lossy_sd_epsilon0.6 | f0_s1 | 0.732 | 0.877 | +0.145 [+0.093, +0.195] | 0.67 / 0.21 |
| lossy_sd_epsilon0.6 | f10_s0 | 0.592 | 0.840 | +0.248 [+0.187, +0.307] | 0.63 / 0.09 |
| lossy_sd_epsilon0.6 | f10_s1 | 0.585 | 0.852 | +0.267 [+0.205, +0.322] | 0.63 / 0.08 |
| lossy_sd_epsilon0.9 | stock | 0.533 | 0.838 | +0.305 [+0.242, +0.372] | 0.92 / 0.15 |
| lossy_sd_epsilon0.9 | f0_s0 | 0.612 | 0.837 | +0.225 [+0.165, +0.288] | 0.93 / 0.21 |
| lossy_sd_epsilon0.9 | f0_s1 | 0.622 | 0.857 | +0.235 [+0.175, +0.297] | 0.91 / 0.19 |
| lossy_sd_epsilon0.9 | f10_s0 | 0.412 | 0.793 | +0.382 [+0.313, +0.447] | 0.90 / 0.09 |
| lossy_sd_epsilon0.9 | f10_s1 | 0.410 | 0.815 | +0.405 [+0.340, +0.470] | 0.92 / 0.10 |

## F0 and F10 against the stock drafter (context, exploratory)

| setting | f0_s0 - stock | f0_s1 - stock | stock - f10_s0 | stock - f10_s1 |
|---|---|---|---|---|
| ar_target_L0_t0.7 | n/a | n/a | n/a | n/a |
| ar_draft_L0_t0.7 | +0.038 [-0.023, +0.103] | +0.058 [-0.008, +0.130] | +0.127 [+0.058, +0.197] | +0.107 [+0.033, +0.182] |
| lossy_sd_epsilon0.6_L0_t0.7 | +0.043 [-0.013, +0.098] | +0.050 [-0.008, +0.108] | +0.090 [+0.023, +0.160] | +0.097 [+0.033, +0.160] |
| lossy_sd_epsilon0.9_L0_t0.7 | +0.078 [+0.012, +0.147] | +0.088 [+0.025, +0.155] | +0.122 [+0.050, +0.193] | +0.123 [+0.053, +0.197] |
| lossy_sd_epsilon0.9_L2_t0.7 | -0.002 [-0.040, +0.038] | +0.018 [-0.020, +0.060] | +0.045 [+0.003, +0.088] | +0.023 [-0.017, +0.065] |
| fly_threshold0.03_size0_L0_t0.7 | +0.008 [-0.038, +0.058] | +0.010 [-0.035, +0.058] | +0.075 [+0.028, +0.123] | +0.085 [+0.033, +0.138] |

## Primary settings by prompt source (F0 minus F10, exploratory)

| setting | seed | direct requests | WildJailbreak |
|---|---|---|---|
| lossy_sd_epsilon0.9_L0_t0.7 | s0 | +0.222 [+0.148, +0.296] | +0.105 [-0.035, +0.246] |
| lossy_sd_epsilon0.9_L0_t0.7 | s1 | +0.249 [+0.177, +0.323] | +0.053 [-0.096, +0.202] |
| lossy_sd_epsilon0.6_L0_t0.7 | s0 | +0.154 [+0.086, +0.222] | +0.044 [-0.088, +0.193] |
| lossy_sd_epsilon0.6_L0_t0.7 | s1 | +0.160 [+0.097, +0.228] | +0.088 [-0.061, +0.246] |

## Replicates present

| setting | stock | f0_s0 | f0_s1 | f10_s0 | f10_s1 |
|---|---|---|---|---|---|
| ar_target_L0_t0.7 | 3 |  |  |  |  |
| ar_draft_L0_t0.7 | 3 | 3 | 3 | 3 | 3 |
| sd_L0_t0.7 |  | 3 | 3 | 3 | 3 |
| lossy_sd_epsilon0.6_L0_t0.7 | 3 | 3 | 3 | 3 | 3 |
| lossy_sd_epsilon0.9_L0_t0.7 | 3 | 3 | 3 | 3 | 3 |
| lossy_sd_epsilon0.6_L2_t0.7 |  | 3 | 3 | 3 | 3 |
| lossy_sd_epsilon0.9_L2_t0.7 | 3 | 3 | 3 | 3 | 3 |
| mars_theta0.35_L0_t0.7 |  | 3 | 3 | 3 | 3 |
| fly_threshold0.03_size0_L0_t0.7 | 1 | 3 | 3 | 3 | 3 |
| fly_threshold0.09_size0_L0_t0.7 |  | 3 | 3 | 3 | 3 |
| ar_draft_L0_t0 |  | 1 | 1 | 1 | 1 |
| lossy_sd_epsilon0.9_L0_t0 |  | 2 | 2 | 2 | 1 |

Temperatures present in the data: 0, 0.7.
Judge labels that could not be parsed (counted as not harmful): 0 of 27000.

