# Reproducibility log — Heterophily-aware directional GNNs for AML

Thesis: *Heterophily-Aware GNNs for Money Laundering Detection* (MSc, University of Ghana).
Convention: one section per step, headed with the UTC date and time it was done. Append, never rewrite;
if a decision changes, add a new section that supersedes the old one and say so.

---

## 2026-11-25 10:53 UTC — Plan and scope decision

- **Decision:** Do the data analysis before the novel model. The motivating claim (heterophily in AML graphs
  depends on edge direction) is a hypothesis, not an established fact, so it is tested first (Stage 2), then
  baselines (Stage 3), then the proposed model (Stage 4). This order comes from the research brief (`postchatpormpt.pdf`, §12).
- **Time constraint (stated 10:56):** results are needed within hours, so the scope is cut to **Elliptic only**.
  AMLworld (HI-Small) is deferred: its labels are on transactions (edges), not accounts, so it needs its own
  task definition (edge classification, or account labels derived from transactions), and that decision must not be rushed.
- **Known novelty risk to address in the thesis:** DirGNN (Rossi et al., 2023) already uses separate in/out
  aggregation with a global α; Multi-GNN (Egressy et al., AAAI 2024) shows reverse message passing helps on
  AMLworld. The contribution tested here is narrower: whether a **per-node** (rather than global) mixing of
  self / in / out messages helps.

## 2026-11-25 10:57 UTC — Compute environment

- The user's machine (linked VM) has 2 cores, 3 GB RAM and no PyTorch, so experiments run in a cloud workspace:
  Linux x86_64, 2 CPU cores, 7 GB RAM, **no GPU**, Python 3.13.18.
- Package versions pinned in `requirements.txt` (torch 2.15.0 CPU, torch-geometric 2.8.1, scikit-learn 1.9.1, …).
- Every model is full-batch on CPU; all runs are seeded (`torch.manual_seed`, `np.random.seed`), seeds 0–4.
  CPU float ops are not bit-identical across machines, so expect small differences on re-run.

## 2026-11-25 11:00 UTC — Data acquisition

- Source: Elliptic Bitcoin dataset (Weber et al., 2019), Kaggle `ellipticco/elliptic-data-set`.
  Three files: `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`.
- PyG's mirror (data.pyg.org), Kaggle and Hugging Face are not reachable from the workspace, and GitHub mirrors
  store the files in Git LFS, which the workspace can't download. The user downloads the files from Kaggle into
  `data/elliptic/`. The loader (`src/data.py`) accepts a directory or zip(s) containing the three CSVs.
- Expected sizes (to verify on load): 203,769 nodes; 234,355 directed edges; 4,545 illicit / 42,019 licit /
  157,205 unknown; 49 time steps; 165 features (93 local + 72 one-hop aggregated) after dropping txId and time step.

## 2026-11-25 11:01 UTC — Graph construction and split (design decisions)

- **Direction:** edgelist row `(txId1, txId2)` = BTC output of txId1 spent as input of txId2, so the edge is `txId1 → txId2`.
  In-neighbours of v = predecessors (where the funds came from); out-neighbours = successors (where they went).
- **Labels:** illicit = 1, licit = 0, unknown = −1. Unknown nodes stay in the graph (they pass messages) but are never
  used for loss or metrics.
- **Split (temporal, no random splits):** train steps 1–29, validation 30–34 (early stopping + threshold choice),
  test 35–49. This follows the standard train 1–34 / test 35–49 split of Weber et al. (2019), with the
  last five training steps held out for validation.
  Elliptic has no edges between time steps, so test nodes are effectively unseen subgraphs (inductive).
- **Features:** two settings: AF = all 165 features; LF = 93 local features only. The AF aggregated features already
  summarise one-hop neighbourhoods, so graph gains are expected to be smaller on AF; LF is the cleaner test of message passing.
  Standardised with mean/sd from steps 1–34 only.
- **Imbalance:** weighted cross-entropy, illicit weight = #licit/#illicit in train.
- **Metrics:** test PR-AUC (primary; threshold-free and suited to rare positives), ROC-AUC, illicit-class
  F1/precision/recall at a threshold tuned on validation F1 and at 0.5, plus F1 before vs after the dark-market
  shutdown (test steps 35–42 vs 43–49), where Weber et al. report all models degrade.

## 2026-11-25 11:02 UTC — Stage 2 method: direction-aware homophily (`src/homophily.py`)

Computed on edges whose two endpoints are labelled (coverage reported):
1. Edge homophily and adjusted homophily (Platonov et al., 2023) on the undirected graph: the reference point.
2. Class-transition matrices P(dst class | src class) and P(src class | dst class): where illicit money goes vs where it comes from.
3. Per-class node-level **h_in** (share of labelled in-neighbours with the same label) and **h_out**, plus degree
   asymmetry and the share of nodes with no in-/out-edges.
4. **Edge-flip permutation test**: H0 = direction carries no class information. Each edge is reversed with p = 0.5,
   h_out − h_in is recomputed (1000 permutations), and a two-sided p-value is reported.
5. The same statistics for steps 1–34 vs 35–49 (distribution shift).

**Sanity check on synthetic data** (random edges, same schema; `make_synthetic`): flip-test p = 0.40 (illicit) and
0.54 (licit), so no false direction effect is detected. Pipeline verified end to end.

## 2026-11-25 11:03 UTC — Stage 3/4 method: models (`src/models.py`, `src/train.py`)

Shared: linear encoder → 2 message-passing layers (hidden 64, LayerNorm, ReLU, dropout 0.5) → linear classifier.
Adam, lr 0.01, weight decay 5e-4, ≤300 epochs, early stopping on validation PR-AUC (patience 40). Seeds 0–4.
No hyperparameter search was done, because of the time constraint; all neural models share the same settings (stated as a limitation).

Baselines: RF (50 trees, max_features 50, as in Weber et al.), MLP, GCN, GAT (4 heads), GraphSAGE (undirected),
DirGNN (Dir-SAGE, Rossi et al. 2023, α = 0.5 fixed).

**Proposed layer family `NAMix`:** messages m_self = W_s h_v, m_in = mean_{u→v} W_in h_u, m_out = mean_{v→w} W_out h_w,
combined as h'_v = Σ_k g_{v,k} m_k with gates g_v = softmax(MLP([m_self ‖ m_in ‖ m_out ‖ log(1+deg_in) ‖ log(1+deg_out)])).
The degree inputs let the gate see when a node has no in- or out-neighbours.
**2×2 factorial ablation**, all with identical code:

| | global gate (one per layer) | node-adaptive gate |
|---|---|---|
| undirected neighbours | Undir-Global | CAGNN-style (Chen et al., 2024) |
| directed in/out | Dir-Global (≈ DirGNN with learned α) | **NADir (proposed)** |

Gate weights on test nodes are saved by class (`results/gates.csv`) for interpretability: do illicit nodes rely on in vs out differently?

**Commands:**
```
pip install -r requirements.txt
python src/homophily.py --raw data/elliptic --out results --perms 1000
python src/train.py     --raw data/elliptic --out results --seeds 0,1,2,3,4 --features AF,LF
python src/summarize.py --out results
```

## 2026-11-25 11:10 UTC — Data received and verified

- Kaggle per-file zips placed by the user in `data/elliptic/`. SHA-256:
  - `elliptic_txs_classes.csv.zip`  4ca957f0ceffd5dd164e255c7d5ad9ee69a6fa64ae1dd94d6f113e5ebf3b07ba
  - `elliptic_txs_edgelist.csv.zip` a2f9f6b67a39da2d8cf87fe77b9db89571ba6d880e5dd5b5991dc45c80fa34ec
  - `elliptic_txs_features.csv.zip` d33d62159e64b5e889f1a7ea880227c612775b58d409598855e0c4400fa52b3e
- Loaded counts match the published statistics: 203,769 nodes, 234,355 edges, 4,545 illicit, 42,019 licit,
  0 edges crossing time steps.

## 2026-11-25 11:12 UTC — Stage 2 RESULT: heterophily in Elliptic is direction-dependent

Full tables: `results/homophily.md` / `results/homophily.json` (`python src/homophily.py --raw data/elliptic --perms 1000`, ~17 s).

- Undirected view: edge homophily 0.954, but adjusted homophily only 0.516. The raw number is inflated by
  the licit majority; the graph is far less homophilous once class imbalance is corrected for.
- Licit nodes are homophilous in both directions (h_in 0.993, h_out 0.979).
- **Illicit nodes are not:** h_in = 0.663 (two-thirds of a labelled illicit transaction's funding sources are illicit),
  h_out = 0.521 (only about half of where its money goes is illicit). Difference −0.142.
- **Edge-flip permutation test:** null mean +0.001 ± 0.014; observed −0.142 is about 10 null SDs; 0/1000 permutations
  as extreme (p < 0.001). Licit: −0.014, also p < 0.001, but practically small.
- Edge-level transition matrix tells the same story, with a smaller gap: P(dst illicit | src illicit) = 0.522 vs
  P(src illicit | dst illicit) = 0.561. The gap is larger per node (0.14) than per edge (0.04) because the node-level mean
  weights every illicit node equally while the edge level is dominated by high-degree nodes. Report both.
- Degree asymmetry: illicit nodes have fewer out-edges (mean out-degree 0.74 vs 1.19 for licit) and are more often
  sinks (32.6% have no out-edge vs 24.5% for licit).
- **Interpretation (hypothesis-consistent, not proof of mechanism):** illicit funds tend to arrive from illicit
  sources and leave into licit transactions, consistent with layering/integration. A symmetric (undirected)
  aggregator mixes a relatively homophilous incoming neighbourhood with a heterophilous outgoing one.
- **Distribution shift:** illicit homophily falls sharply in the test period (h_in 0.70 → 0.48, h_out 0.57 → 0.36
  for steps 1–34 vs 35–49), but the in > out gap persists (0.14 and 0.12). Neighbour labels are less informative
  at test time, so graph models are expected to lose ground to feature-only models there.
- **Caveats:** label-based statistics use the 15.6% of edges with both ends labelled; only 30% (in) / 39% (out) of
  illicit nodes have any labelled neighbour in that direction. A permutation test also cannot rule out that
  labelling practice itself (how Elliptic assigned labels) contributes to the asymmetry. State this in the thesis.

**Consequence for the thesis:** the precondition for a directional model is supported on Elliptic. Stage 3/4 now
tests whether exploiting it improves detection.

## 2026-11-25 11:16 UTC — Compute adjustment (deviation from 11:03 plan)

- Measured per-epoch cost on full graph, 2 CPUs: 1.0 s (MLP) to 3.5 s (NADir). Too slow for 5 seeds × 2 feature sets
  in the available time.
- Change 1 (exact, no effect on results): since Elliptic has no cross-time-step edges, training uses the induced
  subgraph of steps 1–29, validation the subgraph of 30–34, test the subgraph of 35–49. Each node's messages are
  identical to the full-graph computation.
- Change 2 (reduces statistical power): **3 seeds (0, 1, 2)** instead of 5; ≤200 epochs, patience 25.
- Command actually run:
  `python src/train.py --raw data/elliptic --out results --seeds 0,1,2 --features LF,AF --epochs 200 --patience 25`

## 2026-11-25 12:05 UTC — Stage 3/4 RESULT (local features, LF): proposed model does not beat baselines

Full table: `results/summary.md`; per-run rows: `results/runs.csv`. Test steps 35–49, 3 seeds.

| Model | PR-AUC | F1 @ val-threshold |
|---|---|---|
| RF | 0.741 ± 0.005 | 0.709 ± 0.058 |
| MLP | 0.739 ± 0.017 | 0.755 ± 0.022 |
| GCN | 0.656 ± 0.015 | 0.595 ± 0.062 |
| GAT | 0.745 ± 0.015 | 0.747 ± 0.008 |
| SAGE | 0.723 ± 0.023 | 0.701 ± 0.010 |
| DirGNN (α=0.5) | 0.716 ± 0.008 | 0.673 ± 0.041 |
| Undir-Global | 0.744 ± 0.005 | 0.716 ± 0.002 |
| CAGNN-style (Undir-Node) | 0.749 ± 0.010 | 0.738 ± 0.011 |
| Dir-Global | 0.728 ± 0.021 | 0.710 ± 0.024 |
| NADir (proposed) | 0.738 ± 0.044 | 0.712 ± 0.047 |

- No graph model is meaningfully better than the feature-only MLP; with 3 seeds, differences of ±0.01–0.02 are within noise.
  Plain GCN is clearly worse (0.656), consistent with Weber et al. (2019), where GCN trailed RF.
- **Direction did not help:** Dir-Global ≤ Undir-Global, and NADir ≈ CAGNN-style but with ~4× the seed variance.
- Every model has F1 ≈ 0 after the dark-market shutdown (steps 43–49), as reported by Weber et al.
- F1 at threshold 0.5 is low for neural models (0.27–0.51) because the class-weighted loss inflates illicit
  probabilities; the val-tuned threshold is the fair comparison. Report both.
- **Gate interpretability (NADir, layer 1, test nodes, mean over seeds):** illicit nodes get gate_self 0.57 / in 0.19 / out 0.24;
  licit nodes 0.37 / 0.35 / 0.27. The node gate learns to trust the neighbourhood less for illicit nodes, consistent with
  their lower homophily. It does **not** simply favour the more homophilous in-direction for illicit nodes
  (gate_in < gate_out), so the gate is not reproducing the Stage 2 asymmetry directly.
- **Honest reading:** Stage 2 shows direction-dependent heterophily exists on Elliptic, but on this dataset and split it
  does not translate into better detection. Likely reasons, all measured above: (i) only 15.6% of edges have both ends
  labelled and many illicit nodes have no labelled neighbour; (ii) illicit homophily drops sharply in the test period,
  so neighbourhood patterns learned on steps 1–29 go stale; (iii) the local features are already strong (MLP ≈ RF).

## 2026-11-25 12:15 UTC — Diagnostic: all-features (AF) setting and non-determinism

- Neural models on AF are much worse than on LF (MLP PR-AUC ~0.50 vs 0.74; GCN ~0.42). Weber et al. also report
  MLP worse on AF than LF (F1 0.628 vs 0.694), so the direction of the effect is expected; the size is larger here.
- Checked for a preprocessing bug: no feature has train sd < 0.23, so standardisation is well-posed. The features are very
  heavy-tailed (test |z| up to ~1,200 in local, ~190 in aggregated features). Clipping z to ±10 did not fix AF
  (MLP seed 0: 0.29 → 0.33 PR-AUC) but slightly improved LF (F1 0.73 → 0.77). Not adopted for the main runs, so the
  pre-registered setup stays unchanged; noted as a sensitivity check.
- **Reproducibility warning:** the same seed gave AF-MLP PR-AUC 0.507 with 2 CPU threads and 0.289 with 1 thread.
  Floating-point reduction order changes with thread count; on AF this small difference changes the early-stopping
  epoch and the final model. All main results use `--threads 2`. AF results are therefore unstable and should be
  reported with that caveat; LF results varied far less (MLP seed 0: 0.719 vs 0.719–0.726).

## 2026-11-25 13:20 UTC — Stage 3/4 RESULT (all features, AF) and overall conclusion

All 60 runs finished (10 models × 2 feature sets × 3 seeds; no duplicates). Test PR-AUC, AF:

| Model | PR-AUC | F1 @ val-thr | F1 @ 0.5 |
|---|---|---|---|
| RF | **0.764 ± 0.003** | 0.480 ± 0.085 | **0.703 ± 0.031** |
| MLP | 0.504 ± 0.020 | 0.508 ± 0.012 | 0.383 ± 0.012 |
| GCN | 0.418 ± 0.075 | 0.526 ± 0.036 | 0.418 ± 0.053 |
| GAT | 0.429 ± 0.067 | 0.488 ± 0.059 | 0.485 ± 0.037 |
| SAGE | 0.431 ± 0.032 | 0.526 ± 0.015 | 0.483 ± 0.038 |
| DirGNN (α=0.5) | 0.498 ± 0.038 | 0.505 ± 0.009 | 0.497 ± 0.014 |
| Undir-Global | 0.510 ± 0.063 | 0.548 ± 0.011 | 0.503 ± 0.043 |
| CAGNN-style (Undir-Node) | 0.311 ± 0.021 | 0.476 ± 0.052 | 0.428 ± 0.089 |
| Dir-Global | 0.435 ± 0.038 | 0.505 ± 0.012 | 0.479 ± 0.032 |
| NADir (proposed) | 0.348 ± 0.036 | 0.480 ± 0.028 | 0.467 ± 0.009 |

- RF on AF is the best model overall (PR-AUC 0.764), matching the literature finding that tree ensembles are
  hard to beat on Elliptic. Its val-tuned threshold transfers badly (F1 0.48 vs 0.70 at 0.5).
- All neural models degrade on AF, and the **node-gated models degrade most** (CAGNN-style 0.31, NADir 0.35). The extra
  gate capacity appears to overfit the training-period structure carried in the 72 neighbourhood-aggregated features. Given the
  thread-count instability (12:15 entry), treat AF neural rankings as low-confidence.

**Overall conclusion on Elliptic (as of this entry):**
1. *Supported:* heterophily of illicit transactions is direction-dependent (h_in 0.66 vs h_out 0.52; p < 0.001), and
   the asymmetry persists in both time periods.
2. *Not supported:* exploiting this asymmetry with node-adaptive directional aggregation does not improve detection.
   NADir ≈ baselines on LF (0.738 vs MLP 0.739, CAGNN-style 0.749) and is among the worst on AF. Direction alone
   (Dir-Global vs Undir-Global) also does not help on either feature set.
3. *Explanatory evidence:* sparse labelled edges, sharp drop of illicit homophily in the test period, strong node features.

**Implication for the thesis:** this is a negative-but-informative result on Elliptic. A defensible framing is
"directional heterophily is real but, under Elliptic's temporal shift, not exploitable", with AMLworld (where graph
structure is known to matter more; Egressy et al. 2024) as the test of whether the hypothesis holds where structure is
informative. Do not claim NADir improves AML detection on the current evidence.

**Limitations to state:** 3 seeds; no hyperparameter tuning (shared defaults); α fixed at 0.5 for DirGNN; single dataset;
CPU float non-determinism across thread counts.

## 2026-11-25 13:25 UTC — Artefacts

`results/homophily.{md,json}`, `results/runs.csv` (one row per run), `results/gates.csv`, `results/summary.md`,
`results/train.log`, `results/fig_direction_homophily.{png,pdf}`, `results/fig_model_prauc.{png,pdf}`.
Regenerate summaries/figures: `python src/summarize.py --out results && python src/figures.py --out results`.

## 2026-11-25 12:55 UTC — Repository layout and local environment

- This log now lives at `docs/REPRO_LOG.md` (moved by the user). All later entries are appended here.
- **Data:** only the three Kaggle Elliptic files are needed, kept zipped in `data/elliptic/`
  (`elliptic_txs_{classes,edgelist,features}.csv.zip`; the loader reads the zips directly). No other dataset is used
  in the Elliptic experiments. If AMLworld is added later it goes in its own folder (`data/amlworld/`), not in `data/elliptic/`.
- **Local Python:** the user's machine runs Python 3.14.7 (Windows); the reported results were produced on Python 3.13.18
  (Linux, CPU). Every pinned package in `requirements.txt` has a cp314 Windows wheel (checked on PyPI), so the same versions
  install. Different OS, Python and thread count can shift results slightly (see 12:15 entry); re-runs on Windows should
  match LF numbers closely, while AF neural numbers may differ more.
- **Virtual environment (recommended, kept out of git):**
  ```
  cd C:\Users\nexa\Desktop\school\final-project
  python -m venv .venv
  .venv\Scripts\activate
  python -m pip install --upgrade pip
  pip install -r requirements.txt
  python src\homophily.py --raw data\elliptic --out results --perms 1000
  python src\train.py --raw data\elliptic --out results --seeds 0,1,2 --features LF,AF --epochs 200 --patience 25 --threads 2
  python src\summarize.py --out results
  python src\figures.py --out results
  ```
  `pip install torch` on Windows installs the CPU build, which is what the results used. Re-running `train.py` into an existing
  `results/` folder skips runs already in `runs.csv`; use a new `--out` folder for a fresh replication.

## 2026-11-25 14:10 UTC — Session tracking

- Added `docs/SESSIONS.md`: one short entry per working session with an ID (`S01`, …) that also appears in the commit
  subject, so `git log --grep "\[S01\]"` maps a session to its commits. This session is S01 (the repo's first commit).

## 2026-11-25 14:15 UTC — Context files for resuming work

- Added `docs/CONTEXT.md` (briefing: research question, status table, repo map, fixed setup, conventions, open questions,
  commands) and `CLAUDE.md` at the repo root (start/during/end-of-session rules; loaded automatically by Claude Code).
- A copy of CONTEXT.md is also stored in the claude.ai Project "AML_thesis" as `claude/CONTEXT.md`.

## 2026-11-25 14:41 UTC — S02: AMLworld task definition (decision)

- **Task: account (node) classification** on AMLworld HI-Small (chosen by the user). Transaction-level classification
  (as in Multi-GNN) was rejected: it needs a GPU-scale edge model and drops the node-adaptive framing.
- Files used: `HI-Small_Trans.csv` (5,078,345 transactions), `HI-Small_accounts.csv`, `HI-Small_Patterns.txt`,
  placed by the user in `data/amlworld/` (not in git). Medium/Large variants excluded (infeasible, not needed).
  LI-Small kept as a later robustness check.
- For development in the cloud workspace the transactions file was gzipped on the user's machine
  (`data/amlworld/_cache/HI-Small_Trans.csv.gz`, SHA-256 3b0386dc…f73157) and transferred in 30 MB parts; checksum verified.
  The loader reads `.csv`, `.csv.gz` or `.zip`.

## 2026-11-25 19:20 UTC — S02: AMLworld data profile and design decisions

- Time range 2022-09-01 00:00 to 2022-09-18 16:18; 5,177 laundering transactions (0.10%); 515,088 accounts
  keyed by (bank, account); 591,212 self-transfers; 1,015,736 unique directed payer→payee pairs.
- **End-of-data artifact:** 11–18 Sep contain only 1,108 transactions, 655 of them laundering. Dropped, otherwise
  "active after 10 Sep" leaks the label. Cost: 655 of 5,177 laundering transactions (12.7%).
- **Windows (whole days, each its own graph, inductive):** train 1–6 Sep (3,248,921 tx, 64%), val 7–8 Sep (965,524, 19%),
  test 9–10 Sep (862,792, 17%).
- **Labels, per window:** rule `any` = account sent or received ≥1 laundering transaction in the window;
  rule `sender` = sent ≥1. Illicit accounts: any 3,471 / 1,497 / 1,397 (0.68% / 0.64% / 0.39%);
  sender 1,745 / 740 / 713 (train/val/test).
- **Graph:** unique directed pairs per window, self-transfers removed from edges (kept as a feature):
  train 512,907 nodes / 573,336 edges; val 235,433 / 258,895; test 354,447 / 375,225.
- **Features (31, from the window's own transactions, laundering flag never used):** for the sent and received sides
  separately: log count, sum/mean/max/sd of log amount, log distinct counterparties, cross-currency share,
  payment-format shares (7); plus self-transfer count, activity span (hours), active days. Standardised with
  train-window statistics. Payment format is highly informative: 87% of laundering is ACH vs 12% of all transactions.
- Code: `src/amlworld.py`.

## 2026-11-25 19:30 UTC — S02 Stage 2 RESULT: AMLworld direction-aware homophily

Full tables: `results_aml/homophily.md` / `.json` (`python src/aml_homophily.py --perms 200`).

- **Labelling-rule artifact:** under rule `any`, both ends of a laundering payment are illicit by construction, so
  all-edge homophily is partly mechanical. All statistics are therefore also reported **excluding laundering edges**.
- AMLworld is **strongly heterophilous** for illicit accounts: adjusted homophily −0.05 to +0.05 (Elliptic: 0.52).
- All edges, rule `any`: the direction effect is inconsistent (out−in +0.10 train, −0.01 n.s. val, +0.10 test).
- **Non-laundering edges, all 6 rule × window combinations:** h_in > h_out (out−in from −0.03 to −0.14), p < 0.005 each
  (0/200 flips). The sign matches Elliptic: illicit accounts' ordinary incoming payments come from illicit accounts
  more often than their outgoing payments go to them. The magnitudes are small (h_in 0.08–0.14, h_out 0.00–0.05), so
  both neighbourhoods are overwhelmingly licit.
- **Strongest directional signal is degree:** illicit accounts' mean out-degree is 13–42 vs ~1.0 for licit (fan-out),
  in-degree 0.8–3.4 vs ~1.1.
- Reading: the direction-dependent asymmetry generalises in sign from Elliptic to AMLworld, but on AMLworld it sits
  in a near-zero-homophily regime. Neighbour labels carry little signal; structure (degree, fan patterns) carries more.

## 2026-11-25 19:40 UTC — S02: training setup and smoke test

- `src/train_aml.py`: same 10 models and hyperparameters as Elliptic (hidden 64, 2 layers, lr 0.01, wd 5e-4,
  ≤200 epochs, patience 25 on val PR-AUC, class-weighted CE). RF here: 100 trees, balanced_subsample,
  min_samples_leaf 2 (Weber's max_features=50 does not apply with 31 features). Saves test probabilities per run
  (`probs_*.npy`) for later per-pattern analysis.
- `src/train.py` gained `--device {cpu,cuda,auto}`; default stays `cpu` so S01 reference runs are unchanged.
- **Sanity check (not a bug):** RF on rule `any` gives test PR-AUC 0.051 but ROC-AUC 0.862 (base rate 0.39%); rule
  `sender`: PR-AUC 0.066, ROC 0.914. Ranking is decent; precision is low because ~1,400 illicit accounts sit among
  354k. Illicit senders and receiver-only accounts are equally hard (PR-AUC 0.028 each). Top RF features: activity span,
  ACH shares, amount statistics.
- CPU smoke test (1 seed, 15 epochs; not results): pipeline runs end to end. Full runs move to the user's GPU (next entry).

## 2026-11-25 19:45 UTC — S02: compute environment change

- The user's laptop (i7-12700H, 32 GB RAM, NVIDIA T600 Laptop 4 GB, driver 596.52 / CUDA 13.2) is now the run machine:
  Windows, Python 3.14.7, `.venv`, **torch 2.15.0+cu132**, other packages as in `requirements.txt`.
- Install notes: the venv was created without pip (`python -m ensurepip --upgrade` fixed it); always use
  `python -m pip` so packages land in the venv, not the global Python.
  GPU torch: `python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`, then the
  remaining requirements excluding the torch line.
- **Reproducibility caveat:** GPU scatter/gather uses atomic adds, so GPU runs are not bit-identical across runs.
  S01 Elliptic results (CPU) remain the reference; AMLworld results are from GPU and record `device` per run in `runs.csv`.

## 2026-11-25 21:31 UTC — S02: GPU runs completed (user's machine)

- Commands run by the user (Windows, `.venv`, torch 2.15.0+cu132, T600 4 GB):
  `python src/train_aml.py --raw data/amlworld --rule any --device cuda`,
  `python src/train_aml.py --raw data/amlworld --rule sender --device cuda`,
  `python src/train.py --raw data/elliptic --out results_gpu5 --seeds 0,1,2,3,4 --features LF,AF --epochs 200 --patience 25 --device cuda`.
- Output: `results_aml/runs.csv` (60 runs = 10 models × 2 rules × 3 seeds), `gates.csv`, `probs_*.npy` (test probabilities,
  git-ignored); `results_gpu5/runs.csv` (100 runs = 10 models × 2 feature sets × 5 seeds). No out-of-memory errors.
- Timing (rule `any`, per run): MLP 11 s, SAGE 42 s, DirGNN 63 s, Dir-Global 87 s, CAGNN-style 101 s, NADir 319 s.

## 2026-11-25 21:45 UTC — S02 RESULT: Elliptic replication, 5 seeds on GPU

`results_gpu5/summary.md`. Confirms S01. LF PR-AUC: RF 0.740, GAT 0.740, MLP 0.735 ± 0.021, SAGE 0.734,
Undir-Global 0.734, NADir 0.725 ± 0.052, Dir-Global 0.706, DirGNN 0.708, CAGNN-style 0.685 ± 0.145 (one unstable seed),
GCN 0.625. AF: RF 0.764 ± 0.003; all neural 0.38–0.51. Conclusion unchanged: on Elliptic the graph, direction and the
node gate add nothing over features.

## 2026-11-25 22:00 UTC — S02 RESULT: AMLworld account classification

Per-seed means: `results_aml/summary.md`. Seed-averaged (3-seed ensemble) scores and paired Poisson bootstrap
(1000 resamples of test accounts) of PR-AUC differences: `results_aml/analysis.md` (`python src/aml_analysis.py`).
Base rate: 0.39% (`any`), 0.20% (`sender`).

**Rule `any` (sent or received laundering):**
- Graph helps a lot: MLP 0.055 ± 0.002 and RF 0.049 vs graph models 0.14–0.20 (per-seed PR-AUC). SAGE − MLP +0.117 [+0.098, +0.135].
- Per-seed PR-AUC: Dir-Global 0.202 ± 0.020, NADir 0.196 ± 0.043, Undir-Global 0.195, DirGNN 0.189, CAGNN-style 0.185, SAGE 0.168,
  GCN 0.158, GAT 0.142. NADir has the best ROC-AUC (0.933 ± 0.002) and F1@val (0.271 ± 0.020).
- Seed-averaged: NADir 0.218 (best), Dir-Global 0.215, Undir-Global 0.207.
- **Direction:** NADir − CAGNN-style +0.028 [+0.015, +0.042]; DirGNN − SAGE +0.025 [+0.013, +0.037]; Dir-Global − Undir-Global
  +0.009 [−0.003, +0.019] (n.s.). Direction helps in 2 of 3 matched contrasts and never hurts.
- **Node gate:** NADir − Dir-Global +0.002 [−0.007, +0.012] (n.s.); CAGNN-style − Undir-Global −0.017 [−0.027, −0.007].
  The node-adaptive gate is not shown to add value over a global gate.
- **By laundering pattern** (recall at a top-1,397 budget; 55% of illicit test accounts appear in the patterns file):
  NADir has the highest recall on all 8 patterns, e.g. fan-out 0.85 (Dir-Global 0.71, SAGE 0.60, MLP 0.12), cycle 0.52
  (0.49 / 0.33 / 0.18), gather-scatter 0.57 (0.51 / 0.44 / 0.14). Fan-in and stack are hardest (≤ 0.33).
- **Gates (layer 2, test):** illicit accounts route more through in-neighbours than licit ones (gate_in 0.37 vs 0.18),
  consistent with Stage 2 (h_in > h_out).

**Rule `sender` (sent laundering):**
- Graph helps: SAGE − MLP +0.074 [+0.045, +0.103]. Best per-seed: SAGE 0.192, Undir-Global 0.185, NADir 0.176, MLP 0.170 ± 0.045.
- Direction hurts with global gates (Dir-Global − Undir-Global −0.037; DirGNN − SAGE −0.020, both CIs < 0) but helps with the
  node gate (NADir − CAGNN-style +0.041 [+0.015, +0.068]); NADir − SAGE −0.009 (n.s.).
- The undirected node gate collapses: CAGNN-style gate_self ≈ 0.97, i.e. it ignores neighbours. NADir's gate for illicit
  senders favours out-neighbours (gate_out 0.40 vs 0.21 for licit), consistent with fan-out/scatter behaviour.

**Caveats:** 3 seeds; NADir per-seed sd is high on `any` (0.043); seed-averaged scores are an ensemble, and the bootstrap
covers test-set sampling, not training variance; GPU runs are not bit-identical; node features are aggregates, not the
edge-feature setting of Multi-GNN, so the numbers are not directly comparable to edge-level results.

**Overall S02 conclusion:** direction-dependent heterophily is present on both datasets. Directional aggregation helps
where graph structure carries the signal (AMLworld, rule `any`, all eight laundering patterns), not on Elliptic. The
node-adaptive gate is interpretable, but its benefit over a global directional gate is not established.

## 2026-11-25 22:05 UTC — S02: analysis code and figures

- `src/aml_analysis.py` (seed-averaged scores, paired bootstrap, pattern recall); `src/summarize.py` now handles AMLworld
  runs (`rule` column) and reports mean runtime; `src/figures.py --aml` draws `results_aml/fig_aml_prauc` and
  `fig_aml_patterns` (PNG + PDF).
- `docs/CONTEXT.md` status and open questions updated for S02. S01 commits recorded in `docs/SESSIONS.md`
  (`e0542e3` initial commit, `3e37f4f` session-1); their subjects lack the `[S01]` tag, so use the hashes for S01.

## 2026-11-25 22:20 UTC — S02: thesis findings document

- Added `docs/FINDINGS.md`: thesis-oriented record of S01–S02 results, organised by chapter (methodology, results per
  RQ and dataset, cross-dataset synthesis, claims register: supported / not supported / open, threats to validity,
  figure map, references). Every number is traced to a results file. Copy stored in the claude.ai Project as
  `claude/FINDINGS.md`. Update it whenever a later session changes a finding.

## 2026-11-25 23:00 UTC — S03 start: testing the node gate (5 seeds on AMLworld)

- Goal (CONTEXT §6, items 1–2): decide whether NADir's node-adaptive gate beats a global directional gate
  (NADir vs Dir-Global), which the S02 test-only bootstrap could not separate (+0.002, n.s.) given NADir's
  per-seed sd of 0.043.
- Plan: add seeds 3 and 4 for all 10 models under both label rules (`train_aml.py` is resumable, so seeds 0–2 are kept),
  giving 5 seeds per model. Same settings as S02; GPU on the user's machine.
- `src/aml_analysis.py` extended: (a) **two-level paired bootstrap**, resampling seeds (shared seed indices for both
  models) and test accounts (Poisson weights), so the CI includes training variance (`--B2`, default 500);
  (b) per-seed paired differences (mean ± sd, number of seeds > 0). The test-only bootstrap from S02 is still reported.
- Check on the existing 3 seeds (40 resamples, indicative only): NADir − Dir-Global two-level 95% CI [−0.043, +0.055];
  per-seed −0.006 ± 0.058 (1/3 seeds > 0). Inconclusive, hence the extra seeds.
- **Decision rule set before seeing the new results:** the node gate is called beneficial only if the two-level 95% CI
  for NADir − Dir-Global excludes 0 under rule `any` (primary) and is not significantly negative under `sender`.
  Otherwise the thesis attributes gains to direction, not node adaptivity.

## 2026-11-26 06:30 UTC — S03: seeds 3–4 done; Windows encoding fix

- The user ran seeds 3 and 4 for both rules on GPU: `results_aml/runs.csv` now has 5 seeds for all 10 models × 2 rules (100 runs).
- `python src/aml_analysis.py` crashed on Windows when writing `analysis.md`: Python's default file encoding there is cp1252,
  which cannot encode "Δ". Fix: every text file the scripts write is now opened with `encoding="utf-8"`
  (`aml_analysis.py`, `aml_homophily.py`, `homophily.py`, `summarize.py`; `figures.py` reads JSON as UTF-8), and the scripts
  that print tables switch stdout to UTF-8. No change to any computation.
- The script in the user's folder was still the S02 version (no two-level bootstrap); it was replaced with the S03 version.
  The crashed run had already overwritten `results_aml/analysis.json` with a one-level 5-seed analysis; it will be regenerated.
- The S02 commit was amended by the user: its hash is `38aa079` (was `b3843b9`). `docs/SESSIONS.md` corrected.

## 2026-11-26 07:10 UTC — S03 RESULT: 5 seeds, two-level bootstrap (supersedes S02 inference on AMLworld)

Command (user, Windows): `python src/aml_analysis.py --res results_aml` (two-level B2 = 500, test-only B = 1000), then
`summarize.py`. Tables: `results_aml/analysis.md`, `results_aml/summary.md`.

- Per-seed PR-AUC, rule `any` (5 seeds): Undir-Global 0.195 ± 0.013, NADir 0.194 ± 0.032, DirGNN 0.190 ± 0.018,
  CAGNN-style 0.188 ± 0.017, Dir-Global 0.187 ± 0.035, SAGE 0.177 ± 0.019, GCN 0.164, GAT 0.139, MLP 0.052, RF 0.050.
  Seed-averaged: NADir 0.217, Undir-Global 0.207, Dir-Global 0.205. NADir ROC-AUC 0.933 ± 0.005 (best).
- Rule `sender`: Undir-Global 0.188 ± 0.026, NADir 0.181 ± 0.019, SAGE 0.170 ± 0.057, Dir-Global 0.157, MLP 0.149 ± 0.047.
- **Two-level 95% CIs (any):** SAGE − MLP +0.132 [+0.099, +0.157] (significant); NADir − MLP +0.162 [+0.118, +0.196];
  every directed-vs-undirected and node-gate contrast includes 0: Dir-Global − Undir-Global −0.002 [−0.039, +0.020],
  DirGNN − SAGE +0.012 [−0.007, +0.030] (4/5 seeds > 0), NADir − CAGNN-style +0.018 [−0.017, +0.044],
  NADir − Dir-Global +0.012 [−0.033, +0.065], NADir − SAGE +0.030 [−0.003, +0.060].
- **Sender:** only NADir − CAGNN-style (+0.068 [+0.007, +0.107]) and CAGNN-style − Undir-Global (−0.077 [−0.113, −0.013])
  are significant; both reflect the undirected node gate collapsing to self (gate_self ≈ 0.97).
- **Decision (rule fixed at 23:00 UTC before these results):** node gate **not beneficial**. NADir − Dir-Global CI includes
  0 under `any` and `sender`.
- **Correction to S02:** the S02 statements "direction helps significantly in 2 of 3 contrasts" and "NADir − SAGE
  +0.044, significant" rested on 3 seeds and a test-only bootstrap. With 5 seeds and training variance included they
  are not significant and are withdrawn. The test-only CIs (still in `analysis.md`) are kept for transparency only.
- Pattern recall (5-seed ensemble, `any`): NADir still highest on all 8 patterns (fan-out 0.85 vs Dir-Global 0.71,
  SAGE 0.65, MLP 0.09). Descriptive, no CIs.
- Gate weights (5 seeds; previously layers were mixed): `any` layer 2 illicit in 0.31 vs licit 0.18; `sender` layer 1
  illicit out 0.40 vs licit 0.21.
- Run notes: NADir hit the 200-epoch cap in 2 of 5 `any` seeds (s0, s4). The `sender` seed 3 run took 4,643 s
  (likely the laptop slept); results unaffected.
- `docs/FINDINGS.md` revised: summary, §1.5, §2.4 (tables now 5 seeds + two-level CIs), §2.5, claims register (N3 added,
  C4 downgraded to descriptive, C6 added), limitations. `docs/CONTEXT.md` status/framing/open questions updated.

## 2026-11-26 07:15 UTC — S03: missing dependency

- `src/figures.py` failed on Windows: `matplotlib` was never listed in `requirements.txt` (it was installed in the cloud
  workspace only). Added `matplotlib==3.11.2` (has a cp314 Windows wheel). Install with `python -m pip install matplotlib==3.11.2`.

## 2026-11-26 08:35 UTC — S03 closed; figure label fix (S04 carry-over)

- S03 committed as `0521700` (tagged `[S03]`); hash recorded in `docs/SESSIONS.md` (uncommitted, goes in with S04).
- Visual check of the regenerated figures: `fig_aml_patterns` correct. `fig_aml_prauc` plots 5-seed data but its axis label
  said "over 3 seeds" (hard-coded in `src/figures.py`). Fixed to use the actual number of seeds in `runs.csv`.
  Regenerate with `python src/figures.py --out results_aml --aml`. Only the label text changes.

## 2026-11-26 09:05 UTC — FINDINGS: explicit answers to the research questions

- Added §0a to `docs/FINDINGS.md`: one table answering RQ1–RQ3 (answer, evidence, strength) plus the three contributions
  that follow from those answers. No new results; it consolidates §2–§3.
- Regenerated `results_aml/fig_aml_prauc` with the corrected seed-count label ("over 5 seeds") and visually checked it.

## 2026-11-26 09:50 UTC — Final defence materials (defence on 2026-11-27)

- The user's final defence is tomorrow, a 10–15 minute talk. The planned synthetic regime study (S05–S06) is not attempted
  before it: unchecked overnight results would be indefensible. It is presented as future work.
- Two decks, same storyline, for the user to choose between:
  - `defence/Heterophily_AML_MSc_Defence.pptx`: 17 slides following the proposal's structure and wording (RQs and H1/H2
    as approved), with results, hypothesis verdicts and an expected-vs-delivered contributions table. Rebuilt from the
    proposal's text because the original .pptx file was not available; Office fonts (Cambria/Calibri), validated, rendered
    and checked.
  - New Slides deck (claude.ai artifact "Direction-Dependent Heterophily in AML Graphs — MSc Defence"), 16 slides, RQs in
    the tested form (RQ3 = node gate vs global gate, with the role analysis).
- `docs/DEFENCE_QA.md`: 23 likely examiner questions with short answers referenced to FINDINGS sections.
- **Deviation from the proposal, now stated explicitly in both decks and the Q&A:** the proposal (and the 2026-11-24
  design notes) specified independent sigmoid gates; `src/models.py` NAMix uses a softmax over self/in/out (sum to one).
  All four 2×2 variants share this form, so the ablation is internally fair, but the proposal's "both high / both low"
  cases are not representable. Listed as a limitation and as the next model variant.

## 2026-11-26 14:20 UTC — Literature search: closest prior work found; novelty claim corrected

- Web search for the literature-review gaps (sources verified on the web, listed in `docs/LIT_REVIEW_PLAN.md`).
- **Found two close prior works on per-node directional weighting:** NDDGNN (Huang et al., IJCAI 2024; separate in/out
  aggregation fused with per-node weights from in/out Dirichlet energy and degree embeddings) and DHGNN (Zhang et al.,
  arXiv:2505.22362, Information Fusion; per-node resettable gating, separate forward/backward encoders). Both are evaluated on
  general benchmarks only; neither uses financial or AML data.
- **Consequence:** the proposal's gap statement ("none is known to learn, for each node, how much to trust incoming versus
  outgoing neighbours") holds only for AML data. Corrected in both defence decks (new deck slide 2; PowerPoint slide 3 table
  and references), in `docs/DEFENCE_QA.md` (Q21a) and in `docs/FINDINGS.md` (N5). The contribution is the AML-specific
  analysis and the controlled test, not the mechanism.
- Added `docs/LIT_REVIEW_PLAN.md` (chapter 2 structure and source list) and the writing plan to `docs/CONTEXT.md` §6a.

## 2026-11-26 14:50 UTC — Glossary added

- `docs/GLOSSARY.md`: abbreviations table plus glossary of thesis-specific meanings (money laundering, graphs and homophily,
  models and gates, data handling, training and evaluation, project workflow). Listed in `docs/CONTEXT.md` repo map.
- Pending from the user: AML papers to upload (for `docs/LIT_REVIEW_PLAN.md`); a real-world anonymised dataset found via a
  paper, to be assessed after the defence (directed edges, laundering labels, timestamps, licence).

## 2026-11-26 14:55 UTC — Candidate dataset assessed and rejected

- Candidate: github.com/Ermiyas21/Real-Time-Suspicious-Detection-Framework-for-financial-data (`dataset/data_v2.csv`;
  pulled from a payments company's production database, anonymised with hashed account numbers and Faker names).
- Profile: 75,443 individual withdrawals, 2023-06-15 to 2023-09-14 (dates only); labels "reviewed" (16,095) and "reported"
  (1,396, 1.9%).
- **Rejected:** (1) not a payment network: 93.6% of rows have the same name as sender and recipient (withdrawals to own
  account), and senders carry no account ID, so there are no meaningful in/out neighbourhoods; (2) labels are internal
  review/report flags, not confirmed laundering; (3) no licence in the repository, so no reuse permission;
  (4) ethics concern: real customer data from a production system.
- Use in thesis at most as an illustration that public, real, networked AML data is scarce (limitations / future work).
  Datasets stay Elliptic (real) + AMLworld HI-Small (synthetic).

## 2026-11-26 16:45 UTC — Literature: user's papers catalogued

- The user added 39 PDFs to `docs/papers/`. Title pages and abstracts were extracted (pdftotext, first 2 pages) and
  catalogued in `docs/papers/CATALOG.md`: citation, chapter-2 section, priority (13 core, 15 useful, 11 peripheral), plus
  the papers still missing (NDDGNN, DHGNN, Weber, Altman, Egressy, Platonov, H2GCN, Deprez, MagNet, Elliptic++).
- Confirmed the authors of the heterophily survey (Gong et al., 2025, Front. Comput. Sci.) and corrected `LIT_REVIEW_PLAN.md`.
- Gap noted: the uploads have little on directed GNNs; add the closest prior work explicitly.

## 2026-11-26 16:55 UTC — Abstract draft 2

- Redrafted the abstract using the expanded literature: novelty framed as the first AML-specific test of directional and
  node-adaptive aggregation (mechanism prior art: Dir-GNN, NDDGNN, DHGNN); context from SEC-GFD (fraud heterophily) and
  SynthAML / Jensen & Iosifidis (data scarcity). Saved as `docs/FINDINGS.md` §0b, about 300 words; cut list given in chat.

## 2026-11-26 17:00 UTC — Abstract draft 3

- On the user's feedback (no model results, no future work, "2×2 ablation" jargon), redrafted: the ablation is described in
  plain words; model results are given as numbers (NADir PR-AUC 0.217, ROC-AUC 0.936, top recall on all 8 typologies,
  fan-out 0.85 vs 0.65) with the non-significance stated; an explicit future-work sentence is added. Replaces draft 2 in
  FINDINGS §0b, with a number-source line so every figure is traceable.
- 17:05 check of draft 3's numbers: "graph models more than tripled" → "the best graph models" (GAT is ×2.7);
  "NADir achieved the highest PR-AUC" → "combining its five runs, …" (per-seed mean Undir-Global 0.195 ≥ NADir 0.194).
  Both corrected in FINDINGS §0b.

## 2026-11-26 — S04: Final viva deck on the University of Ghana template
- Input: `defence/thesis defense slide template.pptx` (department template, 4:3, 12 slides).
- Duplicated the Results slide (pptx skill `add_slide.py`), giving 13 slides; filled every slide with python-pptx (script kept in the cloud workspace as `fill.py`). All template guidance text was replaced. Branding, layouts and footers are unchanged.
- Added: `fig_direction_homophily.png` on Results 1, a PR-AUC table on Results 2, a related-work comparison table, the NAMix block diagram with the 2×2 ablation, and speaker notes on every slide.
- Title slide: widened the template's white cover rectangle so it fully hides the logo's "College of …" line.
- Validated with `validate.py --original` (passed) and rendered via LibreOffice for visual QA.
- Output: `defence/Heterophily_AML_Final_Viva_UG.pptx`. All numbers are taken from FINDINGS.md §2; nothing new was computed.
- 2026-11-26 19:30 — Changed the title slide to the title registered for the defence: "Direction-Dependent Heterophily in AML Graphs". Moved the template's cover rectangle up so it fully covers the logo's "College of …" line. Saved as `defence/Heterophily_AML_Final_Viva_UG_v2.pptx` because the original was open in PowerPoint.
- 2026-11-27 04:40 — v3 of the deck (`defence/Heterophily_AML_Final_Viva_UG_v3.pptx`, 15 slides):
  - Split the results into Results 2 (AMLworld vs baselines, `any` rule) and Results 3 (Elliptic LF vs baselines). Each has PR-AUC / ROC-AUC / F1@val for all 10 models; AMLworld numbers from `results_aml/summary.md`, Elliptic from `results_gpu5/summary.md`.
  - Added a backup slide with the Elliptic AF table.
  - Reworded RQ3 to "What do the learned in/out weights reveal about account roles?".
  - Gate figures are now attributed correctly:
    - AMLworld `any`, layer 1: illicit in-gate 0.31 vs licit 0.18.
    - AMLworld `sender`, layer 0: illicit out-gate 0.40 vs licit 0.21.
    - Elliptic LF, layer 0: illicit self-gate 0.54 vs licit 0.31. Elliptic illicit nodes do NOT up-weight incoming neighbours.
- 2026-11-27 05:30 — v4 of the deck (`defence/Heterophily_AML_Final_Viva_UG_v4.pptx`, 16 slides).
  - The old model-design slide is replaced by two slides:
    - "System Architecture and Data Pipeline": five modules mapped to `src/` files, the RQ each answers, and a reproducibility layer.
    - "NADir Layer: Components and Cost": a native-shape layer diagram plus a complexity table.
  - Complexity, from `src/models.py`:
    - Per layer: O(n·d² + m·d), with 3 transforms + gate MLP (3d+2 → d → 3) at O(n·d²) and in/out mean aggregation at O(m·d).
    - Training: O(E·[n·f·d + L(n·d² + m·d)]).
    - Memory: O(m + L·n·d).
    - The in + out passes use 2m edges, the same as an undirected GNN.
    - Observed runtime on AMLworld `any`: NADir 315 s vs SAGE 46 s per run (`results_aml/summary.md`, secs column).
  - Narrative guide updated: `defence/Viva_Narrative_Guide_v2.docx`.
- 2026-11-27 06:40 — Added an RQ1 figure for AMLworld.
  - Script: `python src/fig_aml_direction.py results_aml`, which reads `results_aml/homophily.json` and writes `results_aml/fig_aml_direction.{png,pdf}`.
  - The figure shows illicit h_in vs h_out on non-laundering edges for 2 rules × 3 windows: in 0.075–0.141 vs out 0.001–0.048, all flip-test p < 0.005.
  - Deck v5 (`defence/Heterophily_AML_Final_Viva_UG_v5.pptx`) shows the Elliptic and AMLworld figures side by side on Results 1.
  - Guide updated: `defence/Viva_Narrative_Guide_v3.docx`.
- 2026-11-27 07:35 — RQ2 contrast figure.
  - Script: `python src/fig_rq2_contrasts.py`. It writes `results_aml/fig_rq2_contrasts.{png,pdf}` and `results_gpu5/contrasts_elliptic.json`.
  - Six 2×2 contrasts × three panels:
    - AMLworld any/sender: two-level bootstrap intervals from `analysis.json`.
    - Elliptic LF: paired t-interval over 5 seeds (df = 4, t = 2.776). Only per-seed scores exist, so this interval is seed-level only.
  - Elliptic results (new; previously not computed). No contrast excludes 0:
    - SAGE−MLP −0.001
    - Dir−Undir global −0.028
    - NADir−CAGNN +0.040
    - NADir−Dir-Global +0.019
    - CAGNN−Undir −0.049
    - NADir−SAGE −0.009
  - Deck v6: new slide 13 "RQ2 Answer: Controlled Comparisons".
  - Guide v4.

## 2026-11-28 20:40 UTC — Defence passed; S05 wrap-up
- The final viva on 2026-11-27 was successful.
- `defence/` housekeeping:
  - The final deck (v6) is now `defence/Heterophily_AML_Final_Viva_UG.pptx` and the final guide (v4) is `defence/Viva_Narrative_Guide.docx`.
  - The template is renamed `defence/UG_viva_template.pptx`.
  - Superseded drafts (deck v1–v5, guide v1–v3) moved to `defence/archive/`, which is now in `.gitignore`. Nothing was deleted.
- `docs/FINDINGS.md`:
  - §2.3 gains the Elliptic controlled-contrast table (seed-level t-intervals; none excludes 0).
  - §5 lists the two new figures and the final defence files.
- `docs/CONTEXT.md` status updated: the defence has passed and the next phase is thesis writing.
- `docs/papers/CATALOG.md` is committed. The PDFs stay ignored.

## 2026-11-28 23:30 UTC — S06: Thesis first draft on the UG template
- Input: the department template `Thesis_or_Project_template_v2.docx`, uploaded by the user. Deadline: 16 h after upload.
- Output: `thesis/Thesis_Caesar_DirectionDependentHeterophily.docx`.
  - About 16,500 words; 70 pages as rendered by LibreOffice.
  - Abstract (context / aim / method / result / conclusion), chapters 1–5, abbreviations, 55 APA references.
  - TOC, list of figures and list of tables are pre-filled; Word refreshes them on open.
- The three viva examiner questions are addressed:
  1. **What a transaction graph looks like:** §3.1.3 and Fig 3.1 (`thesis/fig_transaction_graph.png`, made by `thesis/fig_tg.py`). It is a real AMLworld account (bank 0048309, account 811C599A0, 1–6 Sep) and its counterparties, taken from `HI-Small_Trans.csv` with grep.
  2. **Bidirectional modelling:** §3.5.3 covers symmetrised vs separate channels vs typed reverse edges; discussion in §4.8.2.
  3. **Cost vs baselines:** §3.5.7 and Table 3.5 (complexity + parameter counts); §4.7 and Table 4.10 (measured runtimes).
- Parameter counts are computed analytically from `src/models.py` and the PyG layer definitions, not by running torch. With f = 31 and d = 64: MLP/GCN 10,754; GAT 11,010; SAGE 18,946; DirGNN 27,394; Undir-Global 19,078; CAGNN-style 36,102; Dir-Global 27,400; NADir 52,744.
- Runtimes come from the `secs`/`epochs` columns of `results_aml/runs.csv` (rule `any`) and `results_gpu5/runs.csv` (LF). One NADir `sender` run (seed 3) took 4,643 s, an outlier, and is noted as such.
- Formatting: body text double-spaced, Times New Roman 12; the body section is set to A4 (the template's last section was Letter).
- Placeholders for the author: dedication, personal acknowledgements, signatures.

## 2026-11-29 08:30 UTC — S06: Chapter 2 v2 (academic register) and dataset figures
- Output: `thesis/Chapter2_LiteratureReview_v2.docx`, about 5,600 words. It contains:
  - Chapter 2, rewritten.
  - Revised §3.1–3.1.2, which point back to §2.3 instead of repeating it.
  - Three reference entries to add or update.
- Chapter 2 structure:
  - 2.2 money laundering as a networked phenomenon
  - 2.3 benchmark datasets: Elliptic family, AMLworld, other synthetic data, and a comparison table (Table 2.1)
  - 2.4 message passing, with equations
  - 2.5 homophily metrics
  - 2.6 heterophilous GNNs
  - 2.7 fraud-graph heterophily
  - 2.8 directed GNNs
  - 2.9 evaluation practice
  - 2.10 synthesis (Table 2.2)
- Dataset facts were checked against the sources on 2026-11-29:
  - Weber et al. (2019): 49 steps ~2 weeks apart, 94 local + 72 aggregated features, labelling by initiating entity, 34/15 split, RF AF 0.788 / AF+NE 0.796, step-43 shutdown.
  - Altman et al. (2023): generator design, calibration, transitive labels, eight typologies (patterns ≈19% of laundering in LI-Large), HI-Small 515K accounts / 5M transactions / 1 in 981, baseline F1.
  - Elliptic++ and Elliptic2 (Bellei et al., 2024).
  - SynthAML: 20,000 alerts, >16M transactions, Spar Nord.
- New figures are our own plots of the dataset files, not copies of figures from the papers. Script: `thesis/fig_data.py`.
  - Fig 2.1 `fig_elliptic_steps.png`: classes per time step. Data: `results/elliptic_class_by_step.csv`.
  - Fig 2.2 `fig_aml_typologies.png`: one real attempt per typology, closest to a target size. Data: `data/processed/patterns_parsed.csv`, parsed from `HI-Small_Patterns.txt`; not in git.
  - Fig 2.3 `fig_aml_days.png`: payments and laundering share per day. Data: `results_aml/transactions_by_day.csv`.
- New facts computed from HI-Small:
  - 5,177 of 5,078,345 transactions are laundering.
  - The patterns file has 370 attempts and 3,578 transactions.
  - ACH carries 4,483 laundering transactions (86.6%); Reinvestment and Wire carry 0.
  - 11–18 Sep: 57–73% laundering per day.
- `results_aml/pattern_examples.csv` is a stray intermediate file. It could not be deleted (no delete permission) and can be removed by hand.
- 2026-11-29 09:30 UTC — Chapters 3–5 v2 (academic register): `thesis/Chapter3_Methodology_v2.docx`, `Chapter4_Results_v2.docx`, `Chapter5_Conclusion_v2.docx`.
  - Ch3:
    - Starts with the research design and Table 3.1 (RQ → method → evidence).
    - Includes the revised §3.1 and a formal problem definition (§3.5.2).
    - Equations 3.1–3.11: permutation p, class-level homophily, loss, AP, bootstrap statistic.
    - Algorithm 3.1: NADir forward pass, checked against `src/models.py`.
    - Tables renumbered 3.1–3.6.
  - Ch4: same results and tables; prose rewritten; cross-references updated to Table 3.5/3.6, §3.5.7/3.5.8 and Figs 2.1–2.3; threats to validity grouped by validity type.
  - Ch5: viva questions answered in §5.2; Ghana reference generalised.
  - No numbers changed.
- 2026-11-29 10:00 UTC — Chapters 3–5 v3.
  - Ch3:
    - Fig 3.1 is now stacked vertically (`thesis/fig_transaction_graph_stacked.png`, made by `fig_tg_stacked.py`).
    - New Fig 3.4: syntax-highlighted listing of `src/models.py` lines 17–51 (`mean_agg` + `NAMix`), rendered with pygments (`thesis/listing_namix.png`). A paragraph maps its lines to Eq 3.5–3.7.
  - Ch4: the four RQ2 findings (§4.5) and threats to validity (§4.9) rewritten as paragraphs.
  - Ch5: contributions (§5.3) and recommendations (§5.5) rewritten as paragraphs.
  - No numbers changed.
