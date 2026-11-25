# Results — Elliptic, temporal split (train 1–29, val 30–34, test 35–49)

Mean ± sd over seeds. Illicit = positive class. `@val` = threshold chosen on validation F1. pre43/post43 = test steps before/after the dark-market shutdown.


## Features: LF (local 93 only)

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | test_f1@val_pre43 | test_f1@val_post43 | secs |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 5 | 0.740 ± 0.005 | 0.880 ± 0.002 | 0.709 ± 0.041 | 0.773 ± 0.126 | 0.666 ± 0.033 | 0.729 ± 0.010 | 0.812 ± 0.028 | 0.022 ± 0.002 | 3 |
| MLP | 5 | 0.735 ± 0.021 | 0.894 ± 0.005 | 0.757 ± 0.018 | 0.882 ± 0.052 | 0.664 ± 0.006 | 0.433 ± 0.071 | 0.848 ± 0.019 | 0.000 ± 0.000 | 2 |
| GCN | 5 | 0.625 ± 0.022 | 0.875 ± 0.003 | 0.593 ± 0.024 | 0.609 ± 0.087 | 0.586 ± 0.035 | 0.275 ± 0.031 | 0.720 ± 0.013 | 0.000 ± 0.000 | 10 |
| GAT | 5 | 0.740 ± 0.010 | 0.911 ± 0.003 | 0.733 ± 0.030 | 0.828 ± 0.081 | 0.661 ± 0.016 | 0.430 ± 0.027 | 0.834 ± 0.008 | 0.017 ± 0.004 | 11 |
| SAGE | 5 | 0.734 ± 0.015 | 0.901 ± 0.008 | 0.710 ± 0.029 | 0.784 ± 0.085 | 0.654 ± 0.031 | 0.438 ± 0.016 | 0.830 ± 0.021 | 0.004 ± 0.007 | 8 |
| DirGNN(a=0.5) | 5 | 0.708 ± 0.027 | 0.901 ± 0.010 | 0.695 ± 0.029 | 0.808 ± 0.045 | 0.611 ± 0.030 | 0.457 ± 0.038 | 0.795 ± 0.024 | 0.003 ± 0.007 | 8 |
| Undir-Global | 5 | 0.734 ± 0.011 | 0.899 ± 0.005 | 0.710 ± 0.019 | 0.777 ± 0.056 | 0.655 ± 0.021 | 0.412 ± 0.043 | 0.834 ± 0.015 | 0.000 ± 0.000 | 10 |
| CAGNN-style (Undir-Node) | 5 | 0.685 ± 0.145 | 0.901 ± 0.007 | 0.704 ± 0.071 | 0.789 ± 0.102 | 0.637 ± 0.053 | 0.465 ± 0.040 | 0.803 ± 0.084 | 0.003 ± 0.006 | 10 |
| Dir-Global | 5 | 0.706 ± 0.054 | 0.903 ± 0.015 | 0.679 ± 0.071 | 0.744 ± 0.136 | 0.634 ± 0.060 | 0.448 ± 0.062 | 0.796 ± 0.056 | 0.003 ± 0.007 | 11 |
| NADir (Dir-Node, proposed) | 5 | 0.725 ± 0.052 | 0.906 ± 0.022 | 0.700 ± 0.065 | 0.777 ± 0.114 | 0.642 ± 0.055 | 0.474 ± 0.028 | 0.808 ± 0.057 | 0.008 ± 0.009 | 14 |

## Features: AF (all 165)

| model | n | test_pr_auc | test_roc_auc | test_f1@val | test_precision@val | test_recall@val | test_f1@0.5 | test_f1@val_pre43 | test_f1@val_post43 | secs |
|---|---|---|---|---|---|---|---|---|---|---|
| RF | 5 | 0.764 ± 0.003 | 0.891 ± 0.003 | 0.579 ± 0.150 | 0.512 ± 0.224 | 0.736 ± 0.020 | 0.706 ± 0.027 | 0.729 ± 0.126 | 0.014 ± 0.005 | 7 |
| MLP | 5 | 0.411 ± 0.102 | 0.837 ± 0.009 | 0.484 ± 0.043 | 0.464 ± 0.030 | 0.506 ± 0.061 | 0.359 ± 0.025 | 0.553 ± 0.052 | 0.016 ± 0.004 | 4 |
| GCN | 5 | 0.438 ± 0.120 | 0.851 ± 0.012 | 0.496 ± 0.053 | 0.538 ± 0.115 | 0.468 ± 0.017 | 0.408 ± 0.077 | 0.567 ± 0.058 | 0.011 ± 0.015 | 8 |
| GAT | 5 | 0.426 ± 0.097 | 0.875 ± 0.014 | 0.517 ± 0.027 | 0.524 ± 0.055 | 0.513 ± 0.027 | 0.493 ± 0.046 | 0.590 ± 0.028 | 0.003 ± 0.004 | 14 |
| SAGE | 5 | 0.473 ± 0.085 | 0.870 ± 0.005 | 0.533 ± 0.011 | 0.489 ± 0.010 | 0.586 ± 0.022 | 0.447 ± 0.027 | 0.611 ± 0.014 | 0.020 ± 0.007 | 7 |
| DirGNN(a=0.5) | 5 | 0.439 ± 0.057 | 0.872 ± 0.003 | 0.504 ± 0.015 | 0.486 ± 0.020 | 0.524 ± 0.031 | 0.493 ± 0.017 | 0.573 ± 0.020 | 0.020 ± 0.003 | 12 |
| Undir-Global | 5 | 0.508 ± 0.080 | 0.873 ± 0.009 | 0.530 ± 0.014 | 0.527 ± 0.020 | 0.532 ± 0.019 | 0.498 ± 0.024 | 0.597 ± 0.015 | 0.017 ± 0.006 | 11 |
| CAGNN-style (Undir-Node) | 5 | 0.384 ± 0.083 | 0.861 ± 0.015 | 0.482 ± 0.046 | 0.480 ± 0.065 | 0.489 ± 0.061 | 0.456 ± 0.071 | 0.551 ± 0.048 | 0.028 ± 0.028 | 15 |
| Dir-Global | 5 | 0.502 ± 0.071 | 0.890 ± 0.009 | 0.540 ± 0.013 | 0.514 ± 0.024 | 0.571 ± 0.023 | 0.515 ± 0.020 | 0.610 ± 0.015 | 0.019 ± 0.004 | 13 |
| NADir (Dir-Node, proposed) | 5 | 0.375 ± 0.101 | 0.867 ± 0.011 | 0.477 ± 0.042 | 0.480 ± 0.030 | 0.477 ± 0.063 | 0.477 ± 0.027 | 0.542 ± 0.047 | 0.018 ± 0.008 | 18 |

## Mean gate weights on test nodes (averaged over seeds)

| features   | model                      |   layer | class   |   gate_self |   gate_in |   gate_out |   gate_nbr |
|:-----------|:---------------------------|--------:|:--------|------------:|----------:|-----------:|-----------:|
| AF         | CAGNN-style (Undir-Node)   |       0 | illicit |       0.657 |   nan     |    nan     |      0.343 |
| AF         | CAGNN-style (Undir-Node)   |       0 | licit   |       0.511 |   nan     |    nan     |      0.489 |
| AF         | CAGNN-style (Undir-Node)   |       1 | illicit |       0.626 |   nan     |    nan     |      0.374 |
| AF         | CAGNN-style (Undir-Node)   |       1 | licit   |       0.563 |   nan     |    nan     |      0.437 |
| AF         | Dir-Global                 |       0 | illicit |       0.436 |     0.26  |      0.304 |    nan     |
| AF         | Dir-Global                 |       0 | licit   |       0.436 |     0.26  |      0.304 |    nan     |
| AF         | Dir-Global                 |       1 | illicit |       0.376 |     0.279 |      0.346 |    nan     |
| AF         | Dir-Global                 |       1 | licit   |       0.375 |     0.279 |      0.346 |    nan     |
| AF         | NADir (Dir-Node, proposed) |       0 | illicit |       0.422 |     0.3   |      0.278 |    nan     |
| AF         | NADir (Dir-Node, proposed) |       0 | licit   |       0.26  |     0.514 |      0.226 |    nan     |
| AF         | NADir (Dir-Node, proposed) |       1 | illicit |       0.409 |     0.219 |      0.372 |    nan     |
| AF         | NADir (Dir-Node, proposed) |       1 | licit   |       0.371 |     0.287 |      0.341 |    nan     |
| AF         | Undir-Global               |       0 | illicit |       0.652 |   nan     |    nan     |      0.348 |
| AF         | Undir-Global               |       0 | licit   |       0.652 |   nan     |    nan     |      0.348 |
| AF         | Undir-Global               |       1 | illicit |       0.536 |   nan     |    nan     |      0.464 |
| AF         | Undir-Global               |       1 | licit   |       0.536 |   nan     |    nan     |      0.464 |
| LF         | CAGNN-style (Undir-Node)   |       0 | illicit |       0.74  |   nan     |    nan     |      0.26  |
| LF         | CAGNN-style (Undir-Node)   |       0 | licit   |       0.536 |   nan     |    nan     |      0.464 |
| LF         | CAGNN-style (Undir-Node)   |       1 | illicit |       0.636 |   nan     |    nan     |      0.364 |
| LF         | CAGNN-style (Undir-Node)   |       1 | licit   |       0.541 |   nan     |    nan     |      0.459 |
| LF         | Dir-Global                 |       0 | illicit |       0.44  |     0.249 |      0.311 |    nan     |
| LF         | Dir-Global                 |       0 | licit   |       0.44  |     0.249 |      0.311 |    nan     |
| LF         | Dir-Global                 |       1 | illicit |       0.379 |     0.283 |      0.339 |    nan     |
| LF         | Dir-Global                 |       1 | licit   |       0.379 |     0.283 |      0.339 |    nan     |
| LF         | NADir (Dir-Node, proposed) |       0 | illicit |       0.543 |     0.222 |      0.236 |    nan     |
| LF         | NADir (Dir-Node, proposed) |       0 | licit   |       0.307 |     0.43  |      0.263 |    nan     |
| LF         | NADir (Dir-Node, proposed) |       1 | illicit |       0.436 |     0.212 |      0.352 |    nan     |
| LF         | NADir (Dir-Node, proposed) |       1 | licit   |       0.29  |     0.393 |      0.317 |    nan     |
| LF         | Undir-Global               |       0 | illicit |       0.679 |   nan     |    nan     |      0.321 |
| LF         | Undir-Global               |       0 | licit   |       0.679 |   nan     |    nan     |      0.321 |
| LF         | Undir-Global               |       1 | illicit |       0.545 |   nan     |    nan     |      0.455 |
| LF         | Undir-Global               |       1 | licit   |       0.545 |   nan     |    nan     |      0.455 |
