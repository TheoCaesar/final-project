# Results — AMLworld HI-Small, account classification (train 1–6 Sep, val 7–8, test 9–10)

Mean ± sd over seeds. Illicit = positive class. `@val` = threshold chosen on validation F1. Rule `any` = sent or received laundering; `sender` = sent laundering.


## Label rule: any

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | secs |
|---|---|---|---|---|---|---|---|---|
| RF | 5 | 0.050 ± 0.002 | 0.843 ± 0.004 | 0.121 ± 0.004 | 0.083 ± 0.005 | 0.222 ± 0.019 | 0.035 ± 0.005 | 33 |
| MLP | 5 | 0.052 ± 0.007 | 0.874 ± 0.027 | 0.107 ± 0.009 | 0.068 ± 0.011 | 0.301 ± 0.095 | 0.039 ± 0.011 | 9 |
| GCN | 5 | 0.164 ± 0.009 | 0.867 ± 0.017 | 0.210 ± 0.005 | 0.284 ± 0.046 | 0.170 ± 0.010 | 0.080 ± 0.012 | 51 |
| GAT | 5 | 0.139 ± 0.044 | 0.876 ± 0.015 | 0.201 ± 0.029 | 0.207 ± 0.032 | 0.197 ± 0.029 | 0.052 ± 0.012 | 68 |
| SAGE | 5 | 0.177 ± 0.019 | 0.921 ± 0.005 | 0.223 ± 0.007 | 0.209 ± 0.021 | 0.242 ± 0.019 | 0.051 ± 0.007 | 46 |
| DirGNN(a=0.5) | 5 | 0.190 ± 0.018 | 0.925 ± 0.003 | 0.240 ± 0.013 | 0.226 ± 0.047 | 0.266 ± 0.026 | 0.048 ± 0.002 | 63 |
| Undir-Global | 5 | 0.195 ± 0.013 | 0.920 ± 0.006 | 0.226 ± 0.015 | 0.203 ± 0.039 | 0.265 ± 0.029 | 0.046 ± 0.003 | 73 |
| CAGNN-style (Undir-Node) | 5 | 0.188 ± 0.017 | 0.928 ± 0.003 | 0.233 ± 0.011 | 0.219 ± 0.052 | 0.265 ± 0.042 | 0.054 ± 0.001 | 97 |
| Dir-Global | 5 | 0.187 ± 0.035 | 0.924 ± 0.004 | 0.247 ± 0.014 | 0.265 ± 0.048 | 0.238 ± 0.023 | 0.047 ± 0.004 | 76 |
| NADir (Dir-Node, proposed) | 5 | 0.194 ± 0.032 | 0.933 ± 0.005 | 0.272 ± 0.020 | 0.303 ± 0.080 | 0.261 ± 0.037 | 0.047 ± 0.004 | 315 |

## Label rule: sender

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | secs |
|---|---|---|---|---|---|---|---|---|
| RF | 5 | 0.069 ± 0.006 | 0.886 ± 0.005 | 0.163 ± 0.012 | 0.172 ± 0.014 | 0.156 ± 0.019 | 0.060 ± 0.009 | 20 |
| MLP | 5 | 0.149 ± 0.047 | 0.950 ± 0.003 | 0.188 ± 0.082 | 0.327 ± 0.287 | 0.231 ± 0.128 | 0.031 ± 0.005 | 11 |
| GCN | 5 | 0.117 ± 0.011 | 0.917 ± 0.006 | 0.177 ± 0.014 | 0.229 ± 0.028 | 0.149 ± 0.027 | 0.090 ± 0.008 | 45 |
| GAT | 5 | 0.114 ± 0.026 | 0.908 ± 0.013 | 0.170 ± 0.037 | 0.222 ± 0.055 | 0.145 ± 0.041 | 0.122 ± 0.030 | 56 |
| SAGE | 5 | 0.170 ± 0.057 | 0.941 ± 0.031 | 0.225 ± 0.059 | 0.250 ± 0.064 | 0.207 ± 0.060 | 0.068 ± 0.017 | 47 |
| DirGNN(a=0.5) | 5 | 0.126 ± 0.057 | 0.935 ± 0.033 | 0.187 ± 0.059 | 0.188 ± 0.059 | 0.206 ± 0.090 | 0.056 ± 0.026 | 44 |
| Undir-Global | 5 | 0.188 ± 0.026 | 0.955 ± 0.005 | 0.261 ± 0.009 | 0.280 ± 0.046 | 0.250 ± 0.025 | 0.064 ± 0.009 | 60 |
| CAGNN-style (Undir-Node) | 5 | 0.142 ± 0.028 | 0.951 ± 0.005 | 0.162 ± 0.055 | 0.160 ± 0.105 | 0.251 ± 0.073 | 0.040 ± 0.018 | 49 |
| Dir-Global | 5 | 0.157 ± 0.055 | 0.956 ± 0.014 | 0.216 ± 0.058 | 0.243 ± 0.095 | 0.206 ± 0.047 | 0.072 ± 0.023 | 67 |
| NADir (Dir-Node, proposed) | 5 | 0.181 ± 0.019 | 0.961 ± 0.004 | 0.252 ± 0.013 | 0.253 ± 0.051 | 0.268 ± 0.054 | 0.093 ± 0.014 | 1125 |

## Mean gate weights on test nodes (averaged over seeds)

| rule   | model                      |   layer | class   |   gate_self |   gate_in |   gate_out |   gate_nbr |
|:-------|:---------------------------|--------:|:--------|------------:|----------:|-----------:|-----------:|
| any    | CAGNN-style (Undir-Node)   |       0 | illicit |       0.492 |   nan     |    nan     |      0.508 |
| any    | CAGNN-style (Undir-Node)   |       0 | licit   |       0.585 |   nan     |    nan     |      0.415 |
| any    | CAGNN-style (Undir-Node)   |       1 | illicit |       0.638 |   nan     |    nan     |      0.362 |
| any    | CAGNN-style (Undir-Node)   |       1 | licit   |       0.634 |   nan     |    nan     |      0.366 |
| any    | Dir-Global                 |       0 | illicit |       0.378 |     0.282 |      0.34  |    nan     |
| any    | Dir-Global                 |       0 | licit   |       0.378 |     0.282 |      0.34  |    nan     |
| any    | Dir-Global                 |       1 | illicit |       0.347 |     0.315 |      0.338 |    nan     |
| any    | Dir-Global                 |       1 | licit   |       0.348 |     0.314 |      0.337 |    nan     |
| any    | NADir (Dir-Node, proposed) |       0 | illicit |       0.347 |     0.383 |      0.27  |    nan     |
| any    | NADir (Dir-Node, proposed) |       0 | licit   |       0.392 |     0.339 |      0.269 |    nan     |
| any    | NADir (Dir-Node, proposed) |       1 | illicit |       0.371 |     0.31  |      0.319 |    nan     |
| any    | NADir (Dir-Node, proposed) |       1 | licit   |       0.458 |     0.18  |      0.362 |    nan     |
| any    | Undir-Global               |       0 | illicit |       0.567 |   nan     |    nan     |      0.433 |
| any    | Undir-Global               |       0 | licit   |       0.566 |   nan     |    nan     |      0.434 |
| any    | Undir-Global               |       1 | illicit |       0.48  |   nan     |    nan     |      0.52  |
| any    | Undir-Global               |       1 | licit   |       0.48  |   nan     |    nan     |      0.52  |
| sender | CAGNN-style (Undir-Node)   |       0 | illicit |       0.915 |   nan     |    nan     |      0.085 |
| sender | CAGNN-style (Undir-Node)   |       0 | licit   |       0.916 |   nan     |    nan     |      0.085 |
| sender | CAGNN-style (Undir-Node)   |       1 | illicit |       0.836 |   nan     |    nan     |      0.164 |
| sender | CAGNN-style (Undir-Node)   |       1 | licit   |       0.955 |   nan     |    nan     |      0.045 |
| sender | Dir-Global                 |       0 | illicit |       0.402 |     0.23  |      0.368 |    nan     |
| sender | Dir-Global                 |       0 | licit   |       0.402 |     0.23  |      0.367 |    nan     |
| sender | Dir-Global                 |       1 | illicit |       0.373 |     0.268 |      0.359 |    nan     |
| sender | Dir-Global                 |       1 | licit   |       0.372 |     0.268 |      0.36  |    nan     |
| sender | NADir (Dir-Node, proposed) |       0 | illicit |       0.466 |     0.134 |      0.4   |    nan     |
| sender | NADir (Dir-Node, proposed) |       0 | licit   |       0.38  |     0.414 |      0.206 |    nan     |
| sender | NADir (Dir-Node, proposed) |       1 | illicit |       0.425 |     0.209 |      0.366 |    nan     |
| sender | NADir (Dir-Node, proposed) |       1 | licit   |       0.517 |     0.118 |      0.365 |    nan     |
| sender | Undir-Global               |       0 | illicit |       0.578 |   nan     |    nan     |      0.422 |
| sender | Undir-Global               |       0 | licit   |       0.579 |   nan     |    nan     |      0.421 |
| sender | Undir-Global               |       1 | illicit |       0.515 |   nan     |    nan     |      0.485 |
| sender | Undir-Global               |       1 | licit   |       0.514 |   nan     |    nan     |      0.486 |
