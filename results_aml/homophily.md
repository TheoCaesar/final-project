# Direction-aware homophily, AMLworld HI-Small (account level)

Windows: train 1–6 Sep, val 7–8 Sep, test 9–10 Sep 2022. Edges = unique directed payer→payee pairs.
h_in / h_out = mean over illicit accounts of the share of in-/out-neighbours that are illicit (covered accounts only).
Flip test: H0 = direction carries no class information (each edge reversed with p=0.5).


## all edges

| rule/window | illicit | edges | h_edge | h_adj | illicit h_in | illicit h_out | cov in/out | out−in | null sd | p | licit h_in/h_out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| any/train | 3,471 | 573,336 | 0.912 | 0.054 | 0.380 | 0.480 | 0.87/0.78 | +0.100 | 0.008 | 0.000 | 0.921/0.978 |
| any/val | 1,497 | 258,895 | 0.894 | 0.020 | 0.552 | 0.542 | 0.79/0.70 | -0.010 | 0.014 | 0.480 | 0.887/0.990 |
| any/test | 1,397 | 375,225 | 0.910 | 0.011 | 0.443 | 0.545 | 0.83/0.71 | +0.102 | 0.014 | 0.000 | 0.913/0.985 |
| sender/train | 1,745 | 573,336 | 0.921 | -0.013 | 0.215 | 0.141 | 0.74/1.00 | -0.074 | 0.008 | 0.000 | 0.922/0.991 |
| sender/val | 740 | 258,895 | 0.898 | -0.038 | 0.317 | 0.124 | 0.57/1.00 | -0.193 | 0.013 | 0.000 | 0.887/0.999 |
| sender/test | 713 | 375,225 | 0.915 | -0.032 | 0.227 | 0.128 | 0.66/1.00 | -0.100 | 0.012 | 0.000 | 0.913/0.992 |

## non laundering edges

| rule/window | illicit | edges | h_edge | h_adj | illicit h_in | illicit h_out | cov in/out | out−in | null sd | p | licit h_in/h_out |
|---|---|---|---|---|---|---|---|---|---|---|---|
| any/train | 3,471 | 570,915 | 0.912 | -0.031 | 0.075 | 0.048 | 0.76/0.53 | -0.027 | 0.005 | 0.000 | 0.921/0.978 |
| any/val | 1,497 | 257,884 | 0.894 | -0.048 | 0.111 | 0.017 | 0.54/0.40 | -0.093 | 0.010 | 0.000 | 0.887/0.990 |
| any/test | 1,397 | 374,299 | 0.910 | -0.040 | 0.086 | 0.013 | 0.66/0.40 | -0.072 | 0.008 | 0.000 | 0.913/0.985 |
| sender/train | 1,745 | 570,915 | 0.924 | -0.031 | 0.082 | 0.009 | 0.69/0.50 | -0.073 | 0.008 | 0.000 | 0.925/0.991 |
| sender/val | 740 | 257,884 | 0.901 | -0.047 | 0.141 | 0.006 | 0.51/0.39 | -0.135 | 0.018 | 0.000 | 0.890/0.999 |
| sender/test | 713 | 374,299 | 0.916 | -0.039 | 0.113 | 0.001 | 0.62/0.40 | -0.111 | 0.014 | 0.000 | 0.915/0.992 |

## Degree (all edges)

| rule/window | illicit in-deg | illicit out-deg | licit in-deg | licit out-deg |
|---|---|---|---|---|
| any/train | 3.42 | 12.72 | 1.10 | 1.04 |
| any/val | 1.88 | 17.90 | 1.09 | 0.99 |
| any/test | 3.44 | 22.10 | 1.05 | 0.98 |
| sender/train | 2.49 | 24.16 | 1.11 | 1.04 |
| sender/val | 0.83 | 35.40 | 1.10 | 0.99 |
| sender/test | 3.07 | 42.48 | 1.05 | 0.98 |
