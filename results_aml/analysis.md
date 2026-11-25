# AMLworld HI-Small — analysis of seed-averaged predictions

Scores below average each model's test probabilities over its 3 seeds, then score once (a 3-seed ensemble),
so they are slightly higher than the per-seed means in summary.md. Bootstrap: 1000 paired Poisson-weighted resamples of test accounts.


## Rule `any` (test illicit = 1,397 of 354,447)

| model | PR-AUC (seed-avg) | ROC-AUC |
|---|---|---|
| RF | 0.053 | 0.873 |
| MLP | 0.057 | 0.892 |
| GCN | 0.162 | 0.865 |
| GAT | 0.173 | 0.889 |
| SAGE | 0.173 | 0.920 |
| DirGNN(a=0.5) | 0.199 | 0.926 |
| Undir-Global | 0.207 | 0.925 |
| CAGNN-style (Undir-Node) | 0.189 | 0.932 |
| Dir-Global | 0.215 | 0.925 |
| NADir (Dir-Node, proposed) | 0.218 | 0.936 |

**Paired bootstrap, PR-AUC difference (95% CI)**

| contrast | Δ PR-AUC | 95% CI | share of resamples ≤ 0 |
|---|---|---|---|
| Dir-Global − Undir-Global (direction, global gate) | +0.009 | [-0.003, +0.019] | 0.077 |
| NADir − CAGNN-style (direction, node gate) | +0.028 | [+0.015, +0.042] | 0.000 |
| CAGNN-style − Undir-Global (node gate, undirected) | -0.017 | [-0.027, -0.007] | 1.000 |
| NADir − Dir-Global (node gate, directed) | +0.002 | [-0.007, +0.012] | 0.296 |
| DirGNN(a=0.5) − SAGE (direction, SAGE family) | +0.025 | [+0.013, +0.037] | 0.000 |
| NADir − SAGE (proposed vs SAGE) | +0.044 | [+0.029, +0.060] | 0.000 |
| NADir − MLP (proposed vs MLP) | +0.161 | [+0.139, +0.182] | 0.000 |
| SAGE − MLP (graph vs no graph) | +0.117 | [+0.098, +0.135] | 0.000 |

**Recall by laundering pattern at a top-1397 budget** (accounts flagged = number of illicit test accounts; 55% of illicit test accounts appear in the patterns file)

| pattern | n accounts | MLP | SAGE | Undir-Global | Dir-Global | CAGNN-style | NADir |
|---|---|---|---|---|---|---|---|
| GATHER-SCATTER | 174 | 0.14 | 0.44 | 0.44 | 0.51 | 0.47 | 0.57 |
| STACK | 168 | 0.11 | 0.21 | 0.22 | 0.25 | 0.28 | 0.32 |
| SCATTER-GATHER | 137 | 0.11 | 0.42 | 0.44 | 0.50 | 0.45 | 0.52 |
| BIPARTITE | 107 | 0.13 | 0.26 | 0.26 | 0.30 | 0.33 | 0.37 |
| FAN-OUT | 98 | 0.12 | 0.60 | 0.65 | 0.71 | 0.71 | 0.85 |
| FAN-IN | 93 | 0.14 | 0.24 | 0.25 | 0.28 | 0.29 | 0.33 |
| CYCLE | 91 | 0.18 | 0.33 | 0.37 | 0.49 | 0.44 | 0.52 |
| RANDOM | 74 | 0.32 | 0.50 | 0.54 | 0.61 | 0.64 | 0.70 |

## Rule `sender` (test illicit = 713 of 354,447)

| model | PR-AUC (seed-avg) | ROC-AUC |
|---|---|---|
| RF | 0.072 | 0.927 |
| MLP | 0.142 | 0.954 |
| GCN | 0.126 | 0.917 |
| GAT | 0.141 | 0.918 |
| SAGE | 0.215 | 0.960 |
| DirGNN(a=0.5) | 0.195 | 0.962 |
| Undir-Global | 0.222 | 0.960 |
| CAGNN-style (Undir-Node) | 0.165 | 0.951 |
| Dir-Global | 0.185 | 0.962 |
| NADir (Dir-Node, proposed) | 0.206 | 0.965 |

**Paired bootstrap, PR-AUC difference (95% CI)**

| contrast | Δ PR-AUC | 95% CI | share of resamples ≤ 0 |
|---|---|---|---|
| Dir-Global − Undir-Global (direction, global gate) | -0.037 | [-0.055, -0.019] | 1.000 |
| NADir − CAGNN-style (direction, node gate) | +0.041 | [+0.015, +0.068] | 0.000 |
| CAGNN-style − Undir-Global (node gate, undirected) | -0.057 | [-0.083, -0.031] | 1.000 |
| NADir − Dir-Global (node gate, directed) | +0.022 | [+0.008, +0.036] | 0.001 |
| DirGNN(a=0.5) − SAGE (direction, SAGE family) | -0.020 | [-0.040, -0.003] | 0.988 |
| NADir − SAGE (proposed vs SAGE) | -0.009 | [-0.031, +0.012] | 0.803 |
| NADir − MLP (proposed vs MLP) | +0.065 | [+0.035, +0.092] | 0.000 |
| SAGE − MLP (graph vs no graph) | +0.074 | [+0.045, +0.103] | 0.000 |

**Recall by laundering pattern at a top-713 budget** (accounts flagged = number of illicit test accounts; 62% of illicit test accounts appear in the patterns file)

| pattern | n accounts | MLP | SAGE | Undir-Global | Dir-Global | CAGNN-style | NADir |
|---|---|---|---|---|---|---|---|
| GATHER-SCATTER | 105 | 0.36 | 0.60 | 0.62 | 0.60 | 0.36 | 0.54 |
| STACK | 99 | 0.25 | 0.35 | 0.33 | 0.38 | 0.30 | 0.36 |
| SCATTER-GATHER | 82 | 0.23 | 0.34 | 0.33 | 0.33 | 0.34 | 0.29 |
| FAN-IN | 71 | 0.30 | 0.30 | 0.31 | 0.20 | 0.30 | 0.17 |
| CYCLE | 69 | 0.26 | 0.46 | 0.46 | 0.48 | 0.29 | 0.39 |
| BIPARTITE | 55 | 0.31 | 0.31 | 0.35 | 0.36 | 0.29 | 0.40 |
| RANDOM | 53 | 0.43 | 0.72 | 0.68 | 0.75 | 0.49 | 0.74 |
| FAN-OUT | 25 | 0.60 | 0.80 | 0.76 | 0.76 | 0.68 | 0.80 |
