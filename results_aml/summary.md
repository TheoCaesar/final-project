# Results — AMLworld HI-Small, account classification (train 1–6 Sep, val 7–8, test 9–10)

Mean ± sd over seeds. Illicit = positive class. `@val` = threshold chosen on validation F1. Rule `any` = sent or received laundering; `sender` = sent laundering.


## Label rule: any

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | secs |
|---|---|---|---|---|---|---|---|---|
| RF | 3 | 0.049 ± 0.000 | 0.842 ± 0.003 | 0.122 ± 0.002 | 0.086 ± 0.001 | 0.209 ± 0.011 | 0.032 ± 0.005 | 38 |
| MLP | 3 | 0.055 ± 0.002 | 0.887 ± 0.002 | 0.111 ± 0.011 | 0.068 ± 0.011 | 0.324 ± 0.055 | 0.045 ± 0.009 | 11 |
| GCN | 3 | 0.158 ± 0.007 | 0.857 ± 0.015 | 0.210 ± 0.006 | 0.277 ± 0.056 | 0.172 ± 0.012 | 0.075 ± 0.012 | 52 |
| GAT | 3 | 0.142 ± 0.029 | 0.877 ± 0.007 | 0.197 ± 0.015 | 0.196 ± 0.022 | 0.199 ± 0.013 | 0.049 ± 0.005 | 67 |
| SAGE | 3 | 0.168 ± 0.013 | 0.918 ± 0.003 | 0.219 ± 0.005 | 0.202 ± 0.005 | 0.239 ± 0.007 | 0.050 ± 0.000 | 42 |
| DirGNN(a=0.5) | 3 | 0.189 ± 0.018 | 0.924 ± 0.002 | 0.244 ± 0.013 | 0.244 ± 0.055 | 0.253 ± 0.027 | 0.047 ± 0.002 | 63 |
| Undir-Global | 3 | 0.195 ± 0.015 | 0.922 ± 0.007 | 0.221 ± 0.017 | 0.182 ± 0.023 | 0.285 ± 0.007 | 0.045 ± 0.004 | 70 |
| CAGNN-style (Undir-Node) | 3 | 0.185 ± 0.019 | 0.928 ± 0.004 | 0.238 ± 0.005 | 0.242 ± 0.057 | 0.246 ± 0.040 | 0.054 ± 0.001 | 101 |
| Dir-Global | 3 | 0.202 ± 0.020 | 0.923 ± 0.005 | 0.253 ± 0.010 | 0.289 ± 0.035 | 0.227 ± 0.020 | 0.045 ± 0.004 | 87 |
| NADir (Dir-Node, proposed) | 3 | 0.196 ± 0.043 | 0.933 ± 0.002 | 0.271 ± 0.020 | 0.316 ± 0.099 | 0.257 ± 0.052 | 0.046 ± 0.004 | 319 |

## Label rule: sender

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | secs |
|---|---|---|---|---|---|---|---|---|
| RF | 3 | 0.068 ± 0.006 | 0.883 ± 0.004 | 0.160 ± 0.015 | 0.171 ± 0.018 | 0.151 ± 0.021 | 0.056 ± 0.005 | 27 |
| MLP | 3 | 0.170 ± 0.045 | 0.952 ± 0.000 | 0.232 ± 0.054 | 0.474 ± 0.280 | 0.172 ± 0.036 | 0.033 ± 0.006 | 8 |
| GCN | 3 | 0.114 ± 0.012 | 0.913 ± 0.005 | 0.171 ± 0.015 | 0.246 ± 0.021 | 0.133 ± 0.022 | 0.089 ± 0.010 | 46 |
| GAT | 3 | 0.106 ± 0.028 | 0.910 ± 0.004 | 0.161 ± 0.047 | 0.227 ± 0.061 | 0.131 ± 0.051 | 0.138 ± 0.015 | 57 |
| SAGE | 3 | 0.192 ± 0.015 | 0.955 ± 0.003 | 0.246 ± 0.006 | 0.263 ± 0.019 | 0.234 ± 0.023 | 0.072 ± 0.011 | 55 |
| DirGNN(a=0.5) | 3 | 0.129 ± 0.052 | 0.938 ± 0.041 | 0.205 ± 0.061 | 0.204 ± 0.078 | 0.211 ± 0.059 | 0.063 ± 0.024 | 41 |
| Undir-Global | 3 | 0.185 ± 0.036 | 0.956 ± 0.006 | 0.262 ± 0.010 | 0.302 ± 0.045 | 0.235 ± 0.014 | 0.068 ± 0.008 | 57 |
| CAGNN-style (Undir-Node) | 3 | 0.146 ± 0.028 | 0.948 ± 0.002 | 0.138 ± 0.062 | 0.115 ± 0.092 | 0.273 ± 0.067 | 0.031 ± 0.005 | 31 |
| Dir-Global | 3 | 0.134 ± 0.064 | 0.952 ± 0.019 | 0.198 ± 0.073 | 0.248 ± 0.134 | 0.175 ± 0.028 | 0.065 ± 0.030 | 56 |
| NADir (Dir-Node, proposed) | 3 | 0.176 ± 0.025 | 0.960 ± 0.005 | 0.253 ± 0.009 | 0.270 ± 0.039 | 0.245 ± 0.041 | 0.092 ± 0.013 | 246 |

## Mean gate weights on test nodes (averaged over seeds)

| rule   | model                      |   layer | class   |   gate_self |   gate_in |   gate_out |   gate_nbr |
|:-------|:---------------------------|--------:|:--------|------------:|----------:|-----------:|-----------:|
| any    | CAGNN-style (Undir-Node)   |       0 | illicit |       0.493 |   nan     |    nan     |      0.507 |
| any    | CAGNN-style (Undir-Node)   |       0 | licit   |       0.523 |   nan     |    nan     |      0.477 |
| any    | CAGNN-style (Undir-Node)   |       1 | illicit |       0.635 |   nan     |    nan     |      0.365 |
| any    | CAGNN-style (Undir-Node)   |       1 | licit   |       0.609 |   nan     |    nan     |      0.391 |
| any    | Dir-Global                 |       0 | illicit |       0.382 |     0.28  |      0.338 |    nan     |
| any    | Dir-Global                 |       0 | licit   |       0.382 |     0.28  |      0.338 |    nan     |
| any    | Dir-Global                 |       1 | illicit |       0.346 |     0.308 |      0.346 |    nan     |
| any    | Dir-Global                 |       1 | licit   |       0.346 |     0.308 |      0.346 |    nan     |
| any    | NADir (Dir-Node, proposed) |       0 | illicit |       0.339 |     0.382 |      0.279 |    nan     |
| any    | NADir (Dir-Node, proposed) |       0 | licit   |       0.396 |     0.357 |      0.247 |    nan     |
| any    | NADir (Dir-Node, proposed) |       1 | illicit |       0.323 |     0.373 |      0.304 |    nan     |
| any    | NADir (Dir-Node, proposed) |       1 | licit   |       0.457 |     0.178 |      0.365 |    nan     |
| any    | Undir-Global               |       0 | illicit |       0.564 |   nan     |    nan     |      0.436 |
| any    | Undir-Global               |       0 | licit   |       0.563 |   nan     |    nan     |      0.437 |
| any    | Undir-Global               |       1 | illicit |       0.48  |   nan     |    nan     |      0.52  |
| any    | Undir-Global               |       1 | licit   |       0.48  |   nan     |    nan     |      0.52  |
| sender | CAGNN-style (Undir-Node)   |       0 | illicit |       0.974 |   nan     |    nan     |      0.026 |
| sender | CAGNN-style (Undir-Node)   |       0 | licit   |       0.932 |   nan     |    nan     |      0.069 |
| sender | CAGNN-style (Undir-Node)   |       1 | illicit |       0.965 |   nan     |    nan     |      0.035 |
| sender | CAGNN-style (Undir-Node)   |       1 | licit   |       0.989 |   nan     |    nan     |      0.012 |
| sender | Dir-Global                 |       0 | illicit |       0.389 |     0.249 |      0.362 |    nan     |
| sender | Dir-Global                 |       0 | licit   |       0.388 |     0.249 |      0.361 |    nan     |
| sender | Dir-Global                 |       1 | illicit |       0.364 |     0.276 |      0.361 |    nan     |
| sender | Dir-Global                 |       1 | licit   |       0.364 |     0.275 |      0.361 |    nan     |
| sender | NADir (Dir-Node, proposed) |       0 | illicit |       0.466 |     0.139 |      0.395 |    nan     |
| sender | NADir (Dir-Node, proposed) |       0 | licit   |       0.405 |     0.383 |      0.212 |    nan     |
| sender | NADir (Dir-Node, proposed) |       1 | illicit |       0.459 |     0.209 |      0.332 |    nan     |
| sender | NADir (Dir-Node, proposed) |       1 | licit   |       0.558 |     0.113 |      0.329 |    nan     |
| sender | Undir-Global               |       0 | illicit |       0.581 |   nan     |    nan     |      0.419 |
| sender | Undir-Global               |       0 | licit   |       0.582 |   nan     |    nan     |      0.418 |
| sender | Undir-Global               |       1 | illicit |       0.512 |   nan     |    nan     |      0.488 |
| sender | Undir-Global               |       1 | licit   |       0.511 |   nan     |    nan     |      0.489 |
