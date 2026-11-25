# Findings for the thesis

Thesis-ready record of what the experiments found, how, and what may and may not be claimed. Organised by thesis
chapter. Every number is traceable to a results file (given in brackets). Update this file when new results change a
finding; record the change in `REPRO_LOG.md`.

Status: S01–S02 (2026-11-25). Datasets: Elliptic, AMLworld HI-Small. Supersedes nothing.

---

## 0. Summary in one paragraph (abstract / conclusion material)

Edge direction shapes heterophily in money-laundering graphs. In both Elliptic and AMLworld, an illicit node's
incoming neighbours are more often illicit than its outgoing neighbours (Elliptic: 0.66 vs 0.52; AMLworld, ordinary
payments: 0.08–0.14 vs 0.00–0.05; edge-flip permutation tests p < 0.005 in every case). Whether this can be exploited
depends on how much of the signal sits in graph structure. On Elliptic, where node features are strong and illicit
homophily drifts over time, no graph model, directed or not, beats a feature-only MLP or random forest. On AMLworld,
where laundering is defined by transaction patterns, graph models triple PR-AUC over feature-only models. Directional
aggregation adds a further significant gain in two of three matched comparisons, and the proposed node-adaptive
directional model (NADir) is the best model and the most sensitive across all eight laundering patterns. The
per-node gate itself, however, is not shown to outperform a single global directional gate, so the gains are
attributable to direction, not to node adaptivity.

---

## 1. Methodology chapter: what was done (and why)

### 1.1 Research questions as tested

- **RQ1 (characterisation):** Is heterophily in AML transaction graphs direction-dependent for illicit nodes?
- **RQ2 (exploitation):** Does directional aggregation improve illicit-node detection over undirected aggregation?
- **RQ3 (node adaptivity):** Does a per-node gate over {self, in, out} messages (NADir) improve on a global gate?

### 1.2 Datasets and task definitions

| | Elliptic (Weber et al., 2019) | AMLworld HI-Small (Altman et al., 2023) |
|---|---|---|
| Node | Bitcoin transaction | Bank account (bank, account) |
| Edge | BTC flow txId1 → txId2 | Payment payer → payee (unique directed pairs per window) |
| Size | 203,769 nodes; 234,355 edges | 515,088 accounts; 5,078,345 transactions |
| Labels | 4,545 illicit / 42,019 licit / 157,205 unknown | Derived per window: rule `any` (sent or received ≥1 laundering tx), rule `sender` (sent ≥1) |
| Split | Temporal: train steps 1–29, val 30–34, test 35–49 | Day windows: train 1–6 Sep, val 7–8, test 9–10 Sep 2022; each window its own graph |
| Features | LF = 93 local; AF = 165 (local + 72 neighbourhood aggregates) | 31 per-account aggregates of the window's own transactions (sent/received counts, amounts, counterparties, currency, payment-format shares, self-transfers, activity span) |
| Positives in test | 1,083 illicit transactions | `any`: 1,397 of 354,447 accounts (0.39%); `sender`: 713 (0.20%) |

[`docs/REPRO_LOG.md` 11:01, 11:10, 19:20 entries; `src/data.py`, `src/amlworld.py`]

### 1.3 Data-handling decisions an examiner will ask about

1. **Temporal splits only**, no random node splits, to avoid look-ahead. Elliptic has no edges across time steps, and
   AMLworld windows are separate graphs, so evaluation is inductive.
2. **AMLworld end-of-data artifact removed.** 11–18 Sep contain 1,108 transactions, 655 of them laundering. Keeping them
   would let "activity after 10 Sep" leak the label. Cost: 655 of 5,177 laundering transactions (12.7%).
3. **Labelling-rule artifact in homophily.** Under rule `any`, both ends of every laundering payment are illicit by
   construction. Homophily is therefore also reported excluding laundering edges (§2.2).
4. **Standardisation** uses training-period statistics only.
5. **Unknown labels** (Elliptic) stay in the graph for message passing but are excluded from loss and metrics.

### 1.4 Models: a controlled 2×2 ablation

All neural models share one implementation and hyperparameters: linear encoder, 2 message-passing layers, hidden 64,
LayerNorm, dropout 0.5, Adam lr 0.01, weight decay 5e-4, ≤200 epochs, early stopping on validation PR-AUC
(patience 25), class-weighted cross-entropy. No hyperparameter search.

NAMix layer: h'_v = g_self·W_s h_v + g_in·mean_{u→v} W_in h_u + g_out·mean_{v→w} W_out h_w,
with gates g = softmax(MLP([messages ‖ log-degrees])) per node, or one learned softmax per layer (global).

| | Global gate | Node-adaptive gate |
|---|---|---|
| Undirected | Undir-Global | CAGNN-style (cf. Chen et al., 2024) |
| Directed (in/out separate) | Dir-Global (≈ DirGNN with learned α) | **NADir (proposed)** |

External baselines: RF, MLP, GCN, GAT (4 heads), GraphSAGE, DirGNN (Dir-SAGE, Rossi et al., 2023, α = 0.5).
[`src/models.py`, `src/train.py`, `src/train_aml.py`]

### 1.5 Evaluation

- Primary metric: **PR-AUC** of the illicit class (threshold-free, suited to 0.2–2% positives). Also ROC-AUC and
  illicit F1 / precision / recall at a validation-tuned threshold.
- Seeds: Elliptic 3 (CPU reference) + 5 (GPU replication); AMLworld 3 (GPU).
- Significance: **edge-flip permutation test** for direction asymmetry (H0: each edge's direction is uninformative;
  1000 permutations Elliptic, 200 AMLworld); **paired Poisson bootstrap** (1000 resamples of test accounts) of PR-AUC
  differences between seed-averaged model scores (AMLworld).
- Elliptic additionally: F1 before/after the dark-market shutdown (step 43). AMLworld additionally: recall per
  laundering pattern (8 types from `HI-Small_Patterns.txt`) at a budget equal to the number of illicit test accounts.

---

## 2. Results chapter

### 2.1 RQ1 on Elliptic: heterophily is direction-dependent (supported)

[`results/homophily.md`, Figure `results/fig_direction_homophily`]

- Edge homophily 0.954 but **adjusted homophily 0.516**: the raw figure is inflated by the licit majority.
- Licit nodes are homophilous in both directions (h_in 0.993, h_out 0.979).
- **Illicit nodes: h_in = 0.663, h_out = 0.521** (share of labelled in-/out-neighbours that are illicit). Difference
  −0.142; permutation null −0.001 ± 0.014 (≈10 SD); p < 0.001.
- Edge-level view, same direction, smaller gap: P(dst illicit | src illicit) = 0.522; P(src illicit | dst illicit) = 0.561.
- Degree: illicit nodes have fewer out-edges (mean 0.74 vs 1.19) and are more often sinks (32.6% vs 24.5%).
- **Temporal drift:** illicit homophily falls from train to test period (h_in 0.70 → 0.48; h_out 0.57 → 0.36); the
  in > out gap persists (0.14, 0.12).
- Coverage caveat: 15.6% of edges have both endpoints labelled; 30% (in) / 39% (out) of illicit nodes have a labelled
  neighbour in that direction.

*Interpretation:* illicit funds tend to arrive from illicit sources and leave into licit transactions, consistent
with layering and integration. A symmetric aggregator averages a relatively homophilous incoming neighbourhood with a
heterophilous outgoing one.

### 2.2 RQ1 on AMLworld: same sign, much weaker, near-zero homophily overall (supported, with nuance)

[`results_aml/homophily.md`]

| View | Finding |
|---|---|
| Overall | Adjusted homophily −0.05 to +0.05 in every window (Elliptic 0.52): illicit accounts' neighbours are overwhelmingly licit. |
| All edges, rule `any` | Direction effect inconsistent (out−in +0.10 train, −0.01 n.s. val, +0.10 test), because it is dominated by the laundering edges that define the labels. |
| **Non-laundering edges, all 6 rule × window cases** | **h_in > h_out every time** (h_in 0.075–0.141, h_out 0.001–0.048; out−in −0.03 to −0.14), p < 0.005 each. Same sign as Elliptic. |
| Degree | Illicit mean out-degree 12.7–42.5 vs ≈1.0 for licit; in-degree 0.8–3.4 vs ≈1.1. Fan-out structure is the dominant directional signal. |

*Interpretation:* the in > out asymmetry generalises in sign across a real (Elliptic) and a synthetic (AMLworld)
dataset, but on AMLworld it sits in a near-zero-homophily regime. There, structure (degree, fan patterns) carries
the signal rather than neighbour labels.

### 2.3 RQ2/RQ3 on Elliptic: no graph model beats features (negative result)

[`results/summary.md` (3 seeds, CPU, reference), `results_gpu5/summary.md` (5 seeds, GPU), Figure `results/fig_model_prauc`]

Test PR-AUC, mean over seeds (reference run / 5-seed replication):

| Model | LF (93 local) | AF (165) |
|---|---|---|
| RF | 0.741 / 0.740 | **0.764 / 0.764** |
| MLP | 0.739 / 0.735 | 0.504 / 0.411 |
| GCN | 0.656 / 0.625 | 0.418 / 0.438 |
| GAT | 0.745 / 0.740 | 0.429 / 0.426 |
| SAGE | 0.723 / 0.734 | 0.431 / 0.473 |
| DirGNN (α = 0.5) | 0.716 / 0.708 | 0.498 / 0.439 |
| Undir-Global | 0.744 / 0.734 | 0.510 / 0.508 |
| CAGNN-style | 0.749 / 0.685 | 0.311 / 0.384 |
| Dir-Global | 0.728 / 0.706 | 0.435 / 0.502 |
| **NADir** | 0.738 / 0.725 | 0.348 / 0.375 |

- On LF, every reasonable graph model is within seed noise of the MLP (0.735–0.739); GCN is clearly worse.
- Neither direction (Dir-Global vs Undir-Global) nor the node gate (NADir vs Dir-Global) helps.
- On AF, RF dominates; neural models degrade and are unstable (the same seed gave 0.51 vs 0.29 PR-AUC with 2 vs 1 CPU
  threads).
- All models collapse after the dark-market shutdown: F1 pre-43 0.74–0.85 vs post-43 ≤ 0.02 (LF).
- NADir gates (LF, layer 1, test): illicit nodes weight self 0.57 / in 0.19 / out 0.24 vs licit 0.37 / 0.35 / 0.27. The
  model learns to trust illicit nodes' neighbourhoods less.

*Why (supported by §2.1):* sparse labelled neighbourhoods, illicit homophily drifting downward in the test period,
and strong node features (Elliptic's AF already contains one-hop aggregates).

### 2.4 RQ2/RQ3 on AMLworld: graph and direction help; node gate unproven

[`results_aml/summary.md`, `results_aml/analysis.md`, Figures `results_aml/fig_aml_prauc`, `fig_aml_patterns`]

**Table A. Test PR-AUC, mean ± sd over 3 seeds (seed-averaged ensemble in brackets).**

| Model | Rule `any` | Rule `sender` |
|---|---|---|
| RF | 0.049 ± 0.000 (0.053) | 0.068 ± 0.006 (0.072) |
| MLP | 0.055 ± 0.002 (0.057) | 0.170 ± 0.045 (0.142) |
| GCN | 0.158 ± 0.007 (0.162) | 0.114 ± 0.012 (0.126) |
| GAT | 0.142 ± 0.029 (0.173) | 0.106 ± 0.028 (0.141) |
| SAGE | 0.168 ± 0.013 (0.173) | **0.192 ± 0.015** (0.215) |
| DirGNN (α = 0.5) | 0.189 ± 0.018 (0.199) | 0.129 ± 0.052 (0.195) |
| Undir-Global | 0.195 ± 0.015 (0.207) | 0.185 ± 0.036 (**0.222**) |
| CAGNN-style | 0.185 ± 0.019 (0.189) | 0.146 ± 0.028 (0.165) |
| Dir-Global | **0.202 ± 0.020** (0.215) | 0.134 ± 0.064 (0.185) |
| **NADir** | 0.196 ± 0.043 (**0.218**) | 0.176 ± 0.025 (0.206) |

NADir also has the best ROC-AUC under both rules (0.933 ± 0.002; 0.960 ± 0.005) and the best F1 at the validation
threshold under `any` (0.271 ± 0.020). Base rates: 0.0039 (`any`), 0.0020 (`sender`).

**Table B. Paired bootstrap of PR-AUC differences (seed-averaged scores, 95% CI).**

| Contrast | What it isolates | Rule `any` | Rule `sender` |
|---|---|---|---|
| SAGE − MLP | graph vs no graph | **+0.117** [+0.098, +0.135] | **+0.074** [+0.045, +0.103] |
| Dir-Global − Undir-Global | direction, global gate | +0.009 [−0.003, +0.019] | **−0.037** [−0.055, −0.019] |
| DirGNN − SAGE | direction, SAGE family | **+0.025** [+0.013, +0.037] | **−0.020** [−0.040, −0.003] |
| NADir − CAGNN-style | direction, node gate | **+0.028** [+0.015, +0.042] | **+0.041** [+0.015, +0.068] |
| CAGNN-style − Undir-Global | node gate, undirected | **−0.017** [−0.027, −0.007] | **−0.057** [−0.083, −0.031] |
| NADir − Dir-Global | node gate, directed | +0.002 [−0.007, +0.012] | **+0.022** [+0.008, +0.036] |
| NADir − SAGE | proposed vs strong baseline | **+0.044** [+0.029, +0.060] | −0.009 [−0.031, +0.012] |

Bold = 95% CI excludes 0.

**Table C. Recall by laundering pattern, rule `any`, top-1,397 budget.** Covers the 55% of illicit test accounts
listed in the patterns file.

| Pattern (n accounts) | MLP | SAGE | Dir-Global | NADir |
|---|---|---|---|---|
| Fan-out (98) | 0.12 | 0.60 | 0.71 | **0.85** |
| Random (74) | 0.32 | 0.50 | 0.61 | **0.70** |
| Gather-scatter (174) | 0.14 | 0.44 | 0.51 | **0.57** |
| Scatter-gather (137) | 0.11 | 0.42 | 0.50 | **0.52** |
| Cycle (91) | 0.18 | 0.33 | 0.49 | **0.52** |
| Bipartite (107) | 0.13 | 0.26 | 0.30 | **0.37** |
| Fan-in (93) | 0.14 | 0.24 | 0.28 | **0.33** |
| Stack (168) | 0.11 | 0.21 | 0.25 | **0.32** |

**Gate behaviour (NADir, last layer, test accounts):**
- Rule `any`: illicit accounts weight in-neighbours more than licit ones (gate_in 0.37 vs 0.18).
- Rule `sender`: illicit senders weight out-neighbours more (gate_out 0.40 vs 0.21).
- The undirected node gate under `sender` collapses to self (gate_self ≈ 0.97), i.e. it ignores the graph.

**Reading:**
1. On AMLworld the graph is essential: +0.07 to +0.12 PR-AUC over the MLP, roughly ×3 under `any`.
2. **Direction helps when labels include both ends of laundering flows (`any`)**: significant in 2 of 3 matched
   contrasts, never significantly negative, and NADir leads on every pattern. Under `sender`, direction helps only
   together with the node gate and hurts the global-gate models.
3. **The node gate is not the source of the gains.** NADir ≈ Dir-Global under `any`; the undirected node gate is
   significantly worse than a global gate under both rules. NADir − Dir-Global is positive only under `sender`.
4. The gates are interpretable and align with the label semantics and with §2.2 (in-neighbours for `any`, out-neighbours
   for senders).

### 2.5 Cross-dataset synthesis

| | Elliptic | AMLworld HI-Small |
|---|---|---|
| Illicit h_in > h_out | Yes, large (0.66 vs 0.52) | Yes, small (≤ 0.14 vs ≤ 0.05; non-laundering edges) |
| Adjusted homophily | 0.52 | ≈ 0 |
| Graph over features | No | Yes (×3 under `any`) |
| Direction over undirected | No | Yes under `any` (2/3 contrasts); mixed under `sender` |
| Node gate over global gate | No | No under `any`; small gain under `sender` |
| Best model | RF (AF) / MLP, GAT (LF) | NADir / Dir-Global (`any`); Undir-Global, SAGE (`sender`) |

---

## 3. Discussion chapter: claims register

**Supported (can be stated):**
- C1. Illicit-node heterophily is direction-dependent in both datasets, with incoming neighbourhoods more homophilous
  than outgoing ones (§2.1, §2.2).
- C2. Raw edge homophily overstates homophily in AML graphs; adjusted homophily should be reported (0.954 → 0.516 on
  Elliptic; ≈ 0 on AMLworld).
- C3. Whether graph models help depends on where the signal lies: not on Elliptic, strongly on AMLworld (§2.3, §2.4).
- C4. On AMLworld (`any`), directional aggregation improves detection over matched undirected models, and NADir is the
  most sensitive model across all eight laundering typologies (§2.4, Tables B, C).
- C5. NADir's gates are class-differentiated and align with the direction analysis (§2.3, §2.4).

**Not supported (must not be claimed):**
- N1. That NADir outperforms baselines in general: it does not on Elliptic, nor under AMLworld `sender`.
- N2. That node-adaptive gating is the source of the improvement: NADir ≈ Dir-Global under `any`.
- N3. Comparability with Multi-GNN or other transaction-level AMLworld results: different task (accounts, not
  transactions) and features (node aggregates, not edge features).

**Open (needs more evidence before the final thesis):**
- O1. Node gate vs global gate with 5+ seeds and modest tuning on AMLworld (NADir per-seed sd 0.043).
- O2. Why direction hurts global-gate models under `sender`, and which label rule should be primary.
- O3. Whether findings hold on LI-Small (low illicit ratio).

## 4. Threats to validity / limitations (for the limitations section)

- **Statistical power:** 3 seeds on AMLworld; the bootstrap covers test-set sampling, not training variance;
  seed-averaged scores are 3-model ensembles.
- **No hyperparameter tuning:** shared defaults favour no model in particular but may under-serve all of them; DirGNN α fixed at 0.5.
- **Non-determinism:** CPU results depend on thread count (Elliptic AF); GPU scatter is non-deterministic. CPU S01 runs are the Elliptic reference.
- **Label construction (AMLworld):** account labels are derived from transaction flags, which induces mechanical
  homophily (handled in §2.2) and makes results depend on the rule (`any` vs `sender`).
- **Synthetic data:** AMLworld is simulated; its typologies (fan-out etc.) may be more regular than real laundering.
- **Elliptic labels:** 77% unknown; label assignment practice could contribute to the observed asymmetry.
- **Feature design (AMLworld):** 31 hand-built aggregates; richer edge features could change the ranking.
- **Computational cost:** NADir is 3–5× slower than global-gate variants (319 s vs 87 s per run on a T600).

## 5. Figures and tables available

| Asset | File | Suggested place |
|---|---|---|
| Illicit h_in vs h_out by period (Elliptic) | `results/fig_direction_homophily.{png,pdf}` | Results, RQ1 |
| Model comparison, Elliptic | `results/fig_model_prauc.{png,pdf}` | Results, Elliptic |
| Model comparison, AMLworld (both rules) | `results_aml/fig_aml_prauc.{png,pdf}` | Results, AMLworld |
| Recall by laundering pattern | `results_aml/fig_aml_patterns.{png,pdf}` | Results / Discussion |
| Full metric tables | `results/summary.md`, `results_gpu5/summary.md`, `results_aml/summary.md` | Appendix |
| Bootstrap contrasts | `results_aml/analysis.md` | Results, AMLworld (Table B) |
| Homophily tables | `results/homophily.md`, `results_aml/homophily.md` | Results, RQ1 / Appendix |

## 6. Key references used in the experiments

- Weber et al. (2019). Anti-money laundering in Bitcoin: experimenting with graph convolutional networks. (Elliptic)
- Altman et al. (2023). Realistic synthetic financial transactions for anti-money laundering models. (AMLworld)
- Rossi et al. (2023). Edge directionality improves learning on heterophilic graphs. (DirGNN)
- Chen et al. (2024). Exploiting neighbor effect: conv-agnostic GNN framework for graphs with heterophily. (CAGNN)
- Platonov et al. (2023). Characterizing graph datasets for node classification: homophily–heterophily dichotomy and beyond. (adjusted homophily)
- Egressy et al. (2024). Provably powerful graph neural networks for directed multigraphs. (Multi-GNN; to be added to the comparison)
- GCPAL (2024). Graph contrastive pretraining for anti-money laundering. Int. J. Computational Intelligence Systems 17:307.
