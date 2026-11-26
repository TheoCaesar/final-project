# AMLworld HI-Small — analysis of seed-averaged predictions

Scores below average each model's test probabilities over its seeds, then score once (a 5-seed ensemble),
so they are slightly higher than the per-seed means in summary.md. Bootstrap: 1000 paired Poisson-weighted resamples of test accounts.


## Rule `any` (test illicit = 1,397 of 354,447)

| model | PR-AUC (seed-avg) | ROC-AUC |
|---|---|---|
| RF | 0.055 | 0.882 |
| MLP | 0.055 | 0.887 |
| GCN | 0.170 | 0.875 |
| GAT | 0.177 | 0.888 |
| SAGE | 0.188 | 0.924 |
| DirGNN(a=0.5) | 0.200 | 0.928 |
| Undir-Global | 0.207 | 0.924 |
| CAGNN-style (Undir-Node) | 0.199 | 0.934 |
| Dir-Global | 0.205 | 0.928 |
| NADir (Dir-Node, proposed) | 0.217 | 0.936 |

**Paired PR-AUC differences (5 seeds per model)**. Test-only CI resamples test accounts; two-level CI also resamples seeds (training variance). Per-seed: mean ± sd of the same-seed difference, and the number of seeds where it is > 0.

| contrast | Δ PR-AUC (seed-avg) | 95% CI test-only | 95% CI two-level | P(Δ ≤ 0) two-level | per-seed Δ | seeds > 0 |
|---|---|---|---|---|---|---|
| Dir-Global − Undir-Global (direction, global gate) | -0.002 | [-0.014, +0.009] | [-0.039, +0.020] | 0.606 | -0.009 ± 0.036 | 2/5 |
| NADir − CAGNN-style (direction, node gate) | +0.018 | [+0.005, +0.031] | [-0.017, +0.044] | 0.176 | +0.006 ± 0.028 | 2/5 |
| CAGNN-style − Undir-Global (node gate, undirected) | -0.008 | [-0.017, +0.002] | [-0.031, +0.016] | 0.724 | -0.008 ± 0.017 | 1/5 |
| NADir − Dir-Global (node gate, directed) | +0.012 | [+0.003, +0.022] | [-0.033, +0.065] | 0.282 | +0.007 ± 0.056 | 2/5 |
| DirGNN(a=0.5) − SAGE (direction, SAGE family) | +0.012 | [-0.000, +0.023] | [-0.007, +0.030] | 0.114 | +0.013 ± 0.012 | 4/5 |
| NADir − SAGE (proposed vs SAGE) | +0.030 | [+0.015, +0.045] | [-0.003, +0.060] | 0.050 | +0.016 ± 0.027 | 3/5 |
| NADir − MLP (proposed vs MLP) | +0.162 | [+0.139, +0.184] | [+0.118, +0.196] | 0.000 | +0.142 ± 0.030 | 5/5 |
| SAGE − MLP (graph vs no graph) | +0.132 | [+0.112, +0.153] | [+0.099, +0.157] | 0.000 | +0.126 ± 0.020 | 5/5 |

**Recall by laundering pattern at a top-1397 budget** (accounts flagged = number of illicit test accounts; 55% of illicit test accounts appear in the patterns file)

| pattern | n accounts | MLP | SAGE | Undir-Global | Dir-Global | CAGNN-style | NADir |
|---|---|---|---|---|---|---|---|
| GATHER-SCATTER | 174 | 0.14 | 0.41 | 0.44 | 0.51 | 0.46 | 0.57 |
| STACK | 168 | 0.10 | 0.21 | 0.23 | 0.24 | 0.27 | 0.34 |
| SCATTER-GATHER | 137 | 0.10 | 0.42 | 0.46 | 0.49 | 0.45 | 0.52 |
| BIPARTITE | 107 | 0.13 | 0.26 | 0.24 | 0.29 | 0.33 | 0.39 |
| FAN-OUT | 98 | 0.09 | 0.65 | 0.66 | 0.71 | 0.68 | 0.85 |
| FAN-IN | 93 | 0.14 | 0.23 | 0.24 | 0.26 | 0.28 | 0.34 |
| CYCLE | 91 | 0.16 | 0.33 | 0.40 | 0.47 | 0.41 | 0.55 |
| RANDOM | 74 | 0.28 | 0.51 | 0.54 | 0.59 | 0.61 | 0.74 |

## Rule `sender` (test illicit = 713 of 354,447)

| model | PR-AUC (seed-avg) | ROC-AUC |
|---|---|---|
| RF | 0.074 | 0.934 |
| MLP | 0.185 | 0.956 |
| GCN | 0.128 | 0.922 |
| GAT | 0.151 | 0.922 |
| SAGE | 0.224 | 0.955 |
| DirGNN(a=0.5) | 0.220 | 0.962 |
| Undir-Global | 0.221 | 0.960 |
| CAGNN-style (Undir-Node) | 0.144 | 0.958 |
| Dir-Global | 0.201 | 0.964 |
| NADir (Dir-Node, proposed) | 0.212 | 0.966 |

**Paired PR-AUC differences (5 seeds per model)**. Test-only CI resamples test accounts; two-level CI also resamples seeds (training variance). Per-seed: mean ± sd of the same-seed difference, and the number of seeds where it is > 0.

| contrast | Δ PR-AUC (seed-avg) | 95% CI test-only | 95% CI two-level | P(Δ ≤ 0) two-level | per-seed Δ | seeds > 0 |
|---|---|---|---|---|---|---|
| Dir-Global − Undir-Global (direction, global gate) | -0.021 | [-0.037, -0.004] | [-0.055, +0.010] | 0.890 | -0.031 ± 0.068 | 2/5 |
| NADir − CAGNN-style (direction, node gate) | +0.068 | [+0.047, +0.089] | [+0.007, +0.107] | 0.008 | +0.039 ± 0.023 | 5/5 |
| CAGNN-style − Undir-Global (node gate, undirected) | -0.077 | [-0.099, -0.055] | [-0.113, -0.013] | 0.986 | -0.046 ± 0.041 | 1/5 |
| NADir − Dir-Global (node gate, directed) | +0.011 | [-0.001, +0.024] | [-0.030, +0.039] | 0.242 | +0.024 ± 0.045 | 3/5 |
| DirGNN(a=0.5) − SAGE (direction, SAGE family) | -0.004 | [-0.021, +0.013] | [-0.070, +0.034] | 0.616 | -0.043 ± 0.099 | 1/5 |
| NADir − SAGE (proposed vs SAGE) | -0.012 | [-0.033, +0.009] | [-0.045, +0.023] | 0.694 | +0.011 ± 0.063 | 2/5 |
| NADir − MLP (proposed vs MLP) | +0.027 | [-0.001, +0.054] | [-0.062, +0.087] | 0.114 | +0.032 ± 0.062 | 3/5 |
| SAGE − MLP (graph vs no graph) | +0.039 | [+0.014, +0.065] | [-0.029, +0.085] | 0.062 | +0.021 ± 0.035 | 3/5 |

**Recall by laundering pattern at a top-713 budget** (accounts flagged = number of illicit test accounts; 62% of illicit test accounts appear in the patterns file)

| pattern | n accounts | MLP | SAGE | Undir-Global | Dir-Global | CAGNN-style | NADir |
|---|---|---|---|---|---|---|---|
| GATHER-SCATTER | 105 | 0.34 | 0.61 | 0.64 | 0.62 | 0.35 | 0.56 |
| STACK | 99 | 0.29 | 0.36 | 0.32 | 0.39 | 0.34 | 0.34 |
| SCATTER-GATHER | 82 | 0.32 | 0.37 | 0.33 | 0.33 | 0.27 | 0.29 |
| FAN-IN | 71 | 0.25 | 0.32 | 0.31 | 0.18 | 0.20 | 0.18 |
| CYCLE | 69 | 0.25 | 0.48 | 0.49 | 0.51 | 0.38 | 0.39 |
| BIPARTITE | 55 | 0.24 | 0.33 | 0.36 | 0.36 | 0.29 | 0.40 |
| RANDOM | 53 | 0.53 | 0.72 | 0.70 | 0.75 | 0.62 | 0.77 |
| FAN-OUT | 25 | 0.68 | 0.80 | 0.76 | 0.76 | 0.60 | 0.76 |
