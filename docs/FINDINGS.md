# Findings for the thesis

Thesis-ready record of what the experiments found, how, and what may and may not be claimed. Organised by thesis
chapter. Every number is traceable to a results file (given in brackets). Update this file when new results change a
finding; record the change in `REPRO_LOG.md`.

Status: S01–S03 (2026-11-26). Datasets: Elliptic, AMLworld HI-Small.
**S03 revision:** AMLworld results now use 5 seeds and a two-level bootstrap that includes training variance. The S02
statements that direction helps "significantly in 2 of 3 contrasts" did not survive this and are withdrawn (§2.4, §3).

---

## 0. Summary in one paragraph (abstract / conclusion material)

Edge direction shapes heterophily in money-laundering graphs. In both Elliptic and AMLworld, an illicit node's
incoming neighbours are more often illicit than its outgoing neighbours (Elliptic: 0.66 vs 0.52; AMLworld, ordinary
payments: 0.08–0.14 vs 0.00–0.05; edge-flip permutation tests p < 0.005 in every case). Whether graph learning can
exploit this depends on how much of the signal sits in graph structure. On Elliptic, where node features are strong
and illicit homophily drifts over time, no graph model beats a feature-only MLP or random forest. On AMLworld, where
laundering is defined by transaction patterns, graph models more than triple PR-AUC over feature-only models, a result
robust to both training and test-set variance. Among graph models, the proposed node-adaptive directional model
(NADir) has the best point estimate (seed-averaged PR-AUC 0.217) and the highest recall on all eight laundering
patterns. However, once training variance is accounted for (5 seeds, two-level bootstrap), its margins over
undirected and globally-gated directional models are not statistically significant. The evidence therefore supports
direction-dependent heterophily and the value of graph structure, but not a reliable gain from directionality or from
node-adaptive gating on these datasets.

---

## 0b. Abstract (draft 3, 2026-11-26; ≈ 320 words; supersedes draft 2)

Graph neural networks (GNNs) are increasingly used to detect money laundering in financial transaction networks. Most of
them aggregate information over an undirected neighbourhood, implicitly assuming homophily, the tendency of linked
entities to share a class. Laundering graphs violate this assumption, and they are directed: the accounts that fund a node
and the accounts it pays play different roles in layering and integration. Directional and node-adaptive message passing
have been proposed for general heterophilous graphs, but they have not been evaluated on anti-money-laundering (AML) data,
where public networked datasets are scarce.

This thesis asks whether heterophily in AML graphs depends on edge direction, and proposes NADir, a node-adaptive
directional aggregation model that learns, for each node, how much to rely on its own features, its incoming neighbours and
its outgoing neighbours. On the real Elliptic Bitcoin dataset and the synthetic AMLworld dataset, illicit nodes' incoming
neighbourhoods were significantly more homophilous than their outgoing ones (Elliptic: 0.66 vs 0.52; permutation tests,
p < 0.005).

NADir was compared with six established baselines and with variants that switch directionality and node-adaptive weighting
on and off, under temporal splits, over five training runs, with tests that account for run-to-run variation. On Elliptic no
graph model outperformed a random forest (PR-AUC 0.764). On AMLworld, the best graph models more than tripled PR-AUC over
feature-only models (0.19 vs 0.05). Combining its five runs, NADir achieved the highest PR-AUC (0.217) and ROC-AUC (0.936),
and the highest recall on all eight laundering typologies (fan-out: 0.85 vs 0.65 for GraphSAGE). Its gates learned class-specific reliance on
incoming or outgoing neighbours. However, its margins over the strongest undirected models were not statistically
significant.

Edge direction therefore shapes heterophily in AML graphs, but exploiting it gave no reliable gain on current benchmarks.
Future work should map, using synthetic graphs, the conditions under which directional message passing helps; test
independent rather than normalised gates; tune all models; incorporate transaction-level features; and validate on real
bank data.

*Keywords:* graph neural networks; heterophily; edge directionality; anti-money laundering; node classification;
Elliptic; AMLworld.

*Number sources:* 0.66 vs 0.52 (§2.1); Elliptic RF 0.764, AF (§2.3); AMLworld 0.19 = best graph models' per-seed means
(Undir-Global 0.195, NADir 0.194, DirGNN 0.190) vs MLP 0.052 / RF 0.050 (Table A, rule "any"); GAT 0.139 is under ×3, hence "best".
NADir is not the best on per-seed mean PR-AUC (Undir-Global 0.195 vs 0.194); "highest" holds for the 5-run ensemble only, hence "combining its five runs"; NADir 0.217 PR-AUC and 0.936 ROC-AUC = 5-seed ensemble, rule "any"
(analysis.md); fan-out 0.85 vs 0.65 (Table C). Cut list for 300/250-word limits: see chat 2026-11-26 17:00.
*Literature basis:* Dir-GNN (Rossi et al., 2023), NDDGNN (Huang et al., 2024), DHGNN (Zhang et al., 2025); SEC-GFD
(Xu et al., 2024); SynthAML (Jensen et al.); Jensen & Iosifidis (2023).

---

## 0a. Answers to the research questions (conclusions chapter material)

| Research question | Answer | Evidence | Strength |
|---|---|---|---|
| **RQ1.** Is heterophily in AML transaction graphs direction-dependent for illicit nodes? | **Yes, on both datasets.** Illicit nodes' incoming neighbours are more often illicit than their outgoing neighbours. | Elliptic: h_in 0.663 vs h_out 0.521, permutation p < 0.001, holds in train and test periods (§2.1). AMLworld, non-laundering edges: h_in > h_out in all 6 rule × window cases, p < 0.005 each, but small (h_in ≤ 0.14) (§2.2). | Strong on Elliptic; consistent but weak on AMLworld. |
| **RQ2.** Does directional aggregation improve illicit-node detection over undirected aggregation? | **Not significantly** on either dataset. | Elliptic: no graph model beats features (§2.3). AMLworld: no directed-vs-undirected contrast excludes 0 at the two-level 95% CI (§2.4, Table B); DirGNN − SAGE positive in 4/5 seeds under `any` but n.s. | Negative result with adequate controls (2×2 ablation, 5 seeds, two-level bootstrap). |
| **RQ3.** Does a node-adaptive gate (NADir) improve on a global gate? | **No.** Not beneficial by the pre-registered decision rule. | NADir − Dir-Global: +0.012 [−0.033, +0.065] (`any`), +0.011 [−0.030, +0.039] (`sender`) (§2.4). | Negative result, pre-registered. |
| Context for RQ2/RQ3: does graph structure help at all? | **Depends on the dataset.** No on Elliptic; yes on AMLworld (`any`). | SAGE − MLP +0.132 [+0.099, +0.157], 5/5 seeds (§2.4). | Strong. |

**What the thesis contributes, given these answers:**
1. Evidence on two datasets (one real, one synthetic) that heterophily in AML graphs is direction-dependent, measured
   with adjusted homophily and an edge-flip permutation test. The test also controls for the mechanical homophily
   created by deriving account labels from transactions (RQ1).
2. A controlled 2×2 ablation (undirected/directed × global/node gate) under temporal, inductive splits with
   training-variance-aware inference, showing that the RQ1 asymmetry does **not** translate into reliable detection gains
   on these datasets, and identifying when graph structure helps at all (RQ2, RQ3).
3. NADir, a directional gate whose learned weights are class-differentiated and interpretable, and which avoids the
   collapse of an undirected node gate (C5, C6). It is the best point estimate on AMLworld (`any`), but not significantly so.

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
- Seeds: Elliptic 3 (CPU reference) + 5 (GPU replication); AMLworld 5 (GPU; seeds 0–2 in S02, 3–4 in S03).
- Significance: **edge-flip permutation test** for direction asymmetry (H0: each edge's direction is uninformative;
  1000 permutations Elliptic, 200 AMLworld). For AMLworld model comparisons, a **two-level paired bootstrap** (500
  resamples) of PR-AUC differences between seed-averaged scores: it resamples seeds (training variance) and test
  accounts (Poisson weights). The test-only bootstrap (1000 resamples) and per-seed paired differences are also reported.
  **Primary inference uses the two-level interval.** Decision rule for the node gate, fixed before the S03 results:
  beneficial only if the two-level 95% CI for NADir − Dir-Global excludes 0 under rule `any` and is not significantly
  negative under `sender`.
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

**Controlled contrasts on Elliptic (LF, 5 seeds; added S05).** Only per-seed scores were saved for Elliptic, so the
interval is a paired t-interval over seeds (df = 4), not the two-level bootstrap used for AMLworld; it captures
training variance only. Source: `results_gpu5/contrasts_elliptic.json` (`src/fig_rq2_contrasts.py`).

| Contrast | Isolates | Δ test PR-AUC [95% CI], seeds > 0 |
|---|---|---|
| SAGE − MLP | graph vs no graph | −0.001 [−0.032, +0.030], 2/5 |
| Dir-Global − Undir-Global | direction, global gate | −0.028 [−0.097, +0.041], 1/5 |
| NADir − CAGNN-style | direction, node gate | +0.040 [−0.168, +0.247], 3/5 |
| NADir − Dir-Global | node gate, directed | +0.019 [−0.105, +0.143], 3/5 |
| CAGNN-style − Undir-Global | node gate, undirected | −0.049 [−0.220, +0.121], 4/5 |
| NADir − SAGE | proposed vs strong baseline | −0.009 [−0.062, +0.043], 3/5 |

No contrast excludes 0. The wide node-gate intervals come from one unstable CAGNN-style seed (sd 0.145).

### 2.4 RQ2/RQ3 on AMLworld: graph helps robustly; direction and node gate within noise

[`results_aml/summary.md`, `results_aml/analysis.md`, Figures `results_aml/fig_aml_prauc`, `fig_aml_patterns`; 5 seeds]

**Table A. Test PR-AUC, mean ± sd over 5 seeds (seed-averaged 5-seed ensemble in brackets).**

| Model | Rule `any` | Rule `sender` |
|---|---|---|
| RF | 0.050 ± 0.002 (0.055) | 0.069 ± 0.006 (0.074) |
| MLP | 0.052 ± 0.007 (0.055) | 0.149 ± 0.047 (0.185) |
| GCN | 0.164 ± 0.009 (0.170) | 0.117 ± 0.011 (0.128) |
| GAT | 0.139 ± 0.044 (0.177) | 0.114 ± 0.026 (0.151) |
| SAGE | 0.177 ± 0.019 (0.188) | 0.170 ± 0.057 (**0.224**) |
| DirGNN (α = 0.5) | 0.190 ± 0.018 (0.200) | 0.126 ± 0.057 (0.220) |
| Undir-Global | **0.195 ± 0.013** (0.207) | **0.188 ± 0.026** (0.221) |
| CAGNN-style | 0.188 ± 0.017 (0.199) | 0.142 ± 0.028 (0.144) |
| Dir-Global | 0.187 ± 0.035 (0.205) | 0.157 ± 0.055 (0.201) |
| **NADir** | 0.194 ± 0.032 (**0.217**) | 0.181 ± 0.019 (0.212) |

NADir also has the best ROC-AUC under both rules (0.933 ± 0.005; 0.961 ± 0.004) and the best F1 at the validation
threshold under `any` (0.272 ± 0.020). Base rates: 0.0039 (`any`), 0.0020 (`sender`). Per-seed rankings among the
graph models change from seed to seed; seed sds (0.01–0.06) are as large as the gaps between models.

**Table B. PR-AUC differences between seed-averaged scores.** Two-level 95% CI (seeds + test accounts) and number of
seeds (of 5) where the same-seed difference is > 0. Bold = two-level CI excludes 0.

| Contrast | Isolates | Rule `any` | Rule `sender` |
|---|---|---|---|
| SAGE − MLP | graph vs no graph | **+0.132 [+0.099, +0.157]**, 5/5 | +0.039 [−0.029, +0.085], 3/5 |
| NADir − MLP | proposed vs no graph | **+0.162 [+0.118, +0.196]**, 5/5 | +0.027 [−0.062, +0.087], 3/5 |
| Dir-Global − Undir-Global | direction, global gate | −0.002 [−0.039, +0.020], 2/5 | −0.021 [−0.055, +0.010], 2/5 |
| DirGNN − SAGE | direction, SAGE family | +0.012 [−0.007, +0.030], 4/5 | −0.004 [−0.070, +0.034], 1/5 |
| NADir − CAGNN-style | direction, node gate | +0.018 [−0.017, +0.044], 2/5 | **+0.068 [+0.007, +0.107]**, 5/5 |
| CAGNN-style − Undir-Global | node gate, undirected | −0.008 [−0.031, +0.016], 1/5 | **−0.077 [−0.113, −0.013]**, 1/5 |
| NADir − Dir-Global | node gate, directed | +0.012 [−0.033, +0.065], 2/5 | +0.011 [−0.030, +0.039], 3/5 |
| NADir − SAGE | proposed vs strong baseline | +0.030 [−0.003, +0.060], 3/5 (P(Δ≤0) = 0.05) | −0.012 [−0.045, +0.023], 2/5 |

The test-only bootstrap (`analysis.md`) is narrower and would call several of these significant (e.g. NADir − Dir-Global
under `any`: [+0.003, +0.022]). It ignores training variance, so it is not used for inference.

**Table C. Recall by laundering pattern, rule `any`, top-1,397 budget, 5-seed ensemble.** Covers the 55% of illicit
test accounts listed in the patterns file. No confidence intervals; treat as descriptive.

| Pattern (n accounts) | MLP | SAGE | Dir-Global | NADir |
|---|---|---|---|---|
| Fan-out (98) | 0.09 | 0.65 | 0.71 | **0.85** |
| Random (74) | 0.28 | 0.51 | 0.59 | **0.74** |
| Gather-scatter (174) | 0.14 | 0.41 | 0.51 | **0.57** |
| Cycle (91) | 0.16 | 0.33 | 0.47 | **0.55** |
| Scatter-gather (137) | 0.10 | 0.42 | 0.49 | **0.52** |
| Bipartite (107) | 0.13 | 0.26 | 0.29 | **0.39** |
| Fan-in (93) | 0.14 | 0.23 | 0.26 | **0.34** |
| Stack (168) | 0.10 | 0.21 | 0.24 | **0.34** |

Under `sender`, no model leads on every pattern (`analysis.md`).

**Gate behaviour (NADir, mean over 5 seeds, test accounts; weights self / in / out):**
- Rule `any`, layer 2: illicit 0.37 / 0.31 / 0.32 vs licit 0.46 / 0.18 / 0.36. Illicit accounts draw more on
  in-neighbours (0.31 vs 0.18), in line with the Stage 2 finding h_in > h_out.
- Rule `sender`, layer 1: illicit 0.47 / 0.13 / 0.40 vs licit 0.38 / 0.41 / 0.21. Illicit senders draw more on
  out-neighbours (0.40 vs 0.21), consistent with fan-out/scatter behaviour. (S02 quoted layer 1 for `sender` and layer 2
  for `any` without saying so; both layers are now named.)
- The undirected node gate (CAGNN-style) under `sender` collapses to self (gate_self ≈ 0.97), ignoring the graph. That is
  why it is significantly worse than Undir-Global there and why NADir − CAGNN-style is significant under `sender`.

**Reading (revised in S03):**
1. **Graph structure matters on AMLworld (`any`)**: +0.13 PR-AUC over the MLP, robust to seeds and test sampling
   (5/5 seeds). Under `sender` the gain is not significant once the MLP's high seed variance is included.
2. **Direction:** no matched directed-vs-undirected contrast is significant at the two-level CI under either rule.
   DirGNN − SAGE (`any`) is positive in 4 of 5 seeds but its CI includes 0. The S02 claim that direction helps
   significantly is **withdrawn**: it rested on 3 seeds and a test-only interval.
3. **Node gate:** by the pre-registered rule, **not shown beneficial**. NADir − Dir-Global CIs include 0 under both
   rules. The only significant node-gate effects concern the undirected gate's collapse under `sender`.
4. NADir is the best point estimate under `any` and the top model on every laundering pattern there, with
   interpretable, class-differentiated gates. These are descriptive advantages, not established superiority.

### 2.5 Cross-dataset synthesis

| | Elliptic | AMLworld HI-Small |
|---|---|---|
| Illicit h_in > h_out | Yes, large (0.66 vs 0.52) | Yes, small (≤ 0.14 vs ≤ 0.05; non-laundering edges) |
| Adjusted homophily | 0.52 | ≈ 0 |
| Graph over features | No | Yes under `any` (×3.4, robust); not significant under `sender` |
| Direction over undirected | No | Not significant (positive tendencies under `any`) |
| Node gate over global gate | No | Not significant |
| Best point estimate | RF (AF) / MLP, GAT (LF) | NADir (`any`); SAGE, Undir-Global (`sender`) |

---

## 3. Discussion chapter: claims register

**Supported (can be stated):**
- C1. Illicit-node heterophily is direction-dependent in both datasets, with incoming neighbourhoods more homophilous
  than outgoing ones (§2.1, §2.2).
- C2. Raw edge homophily overstates homophily in AML graphs; adjusted homophily should be reported (0.954 → 0.516 on
  Elliptic; ≈ 0 on AMLworld).
- C3. Whether graph models help depends on where the signal lies: not on Elliptic; strongly and robustly on AMLworld
  under rule `any` (§2.3, §2.4, Table B).
- C4. On AMLworld (`any`), NADir has the best point estimate, the best ROC-AUC and the highest recall on all eight
  laundering typologies (descriptive; Tables A, C).
- C5. NADir's gates are class-differentiated and align with the direction analysis and with the label semantics (§2.4).
- C6. An undirected node-adaptive gate can collapse to ignoring the graph (CAGNN-style under `sender`), and giving
  the gate separate in/out channels avoids this (NADir − CAGNN-style, `sender`, two-level CI > 0).

**Not supported (must not be claimed):**
- N1. That NADir outperforms baselines in general or significantly: it does not on Elliptic, and on AMLworld its margins
  over the strongest graph baselines are within training variance.
- N2. That node-adaptive gating improves on a global directional gate (pre-registered test: CI includes 0 under both rules).
- N3. That directional aggregation significantly improves detection on these datasets (withdrawn in S03).
- N5. That per-node weighting of in- vs out-neighbours is a new mechanism: NDDGNN (Huang et al., IJCAI 2024) and DHGNN
  (Zhang et al., Information Fusion) already do this on general benchmarks. The novelty is the AML evaluation, not the mechanism.
- N4. Comparability with Multi-GNN or other transaction-level AMLworld results: different task (accounts, not
  transactions) and features (node aggregates, not edge features).

**Open (could still change the picture):**
- O1. Whether modest tuning (learning rate, hidden size, epochs; NADir hit the 200-epoch cap in 2 of 5 `any` seeds)
  separates the graph models.
- O2. Which label rule should be primary, and why the MLP is so seed-unstable under `sender`.
- O3. Whether findings hold on LI-Small (low illicit ratio) and with edge features.

## 4. Threats to validity / limitations (for the limitations section)

- **Statistical power:** 5 seeds on AMLworld. With per-seed sds of 0.01–0.06 PR-AUC, differences between graph models
  below ~0.03 cannot be resolved. Seed-averaged scores are 5-model ensembles; the two-level bootstrap treats the 5 seeds
  as the population of training runs.
- **No hyperparameter tuning:** shared defaults favour no model in particular but may under-serve all of them; DirGNN α fixed at 0.5.
- **Gate form differs from the proposal:** NAMix gates are a softmax over self/in/out (sum to one), not the proposal's
  independent sigmoids, so "both high" or "both low" cannot be expressed. All four 2×2 variants share the form, so the
  ablation is internally fair; independent gates are untested.
- **Non-determinism:** CPU results depend on thread count (Elliptic AF); GPU scatter is non-deterministic. CPU S01 runs are the Elliptic reference.
- **Label construction (AMLworld):** account labels are derived from transaction flags, which induces mechanical
  homophily (handled in §2.2) and makes results depend on the rule (`any` vs `sender`).
- **Synthetic data:** AMLworld is simulated; its typologies (fan-out etc.) may be more regular than real laundering.
- **Elliptic labels:** 77% unknown; label assignment practice could contribute to the observed asymmetry.
- **Feature design (AMLworld):** 31 hand-built aggregates; richer edge features could change the ranking.
- **Computational cost:** NADir is 3–5× slower than global-gate variants (≈ 300 s vs ≈ 75 s per run on a T600, rule `any`).
- **Epoch cap:** NADir reached the 200-epoch limit in 2 of 5 seeds under `any`; it may be under-trained relative to
  faster-converging models.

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
| Illicit h_in vs h_out, AMLworld (non-laundering edges, 2 rules × 3 windows) | `results_aml/fig_aml_direction.{png,pdf}` (`src/fig_aml_direction.py`) | Results, RQ1 |
| RQ2 forest plot: six 2×2 contrasts, AMLworld (two-level) + Elliptic (seed-level) | `results_aml/fig_rq2_contrasts.{png,pdf}` (`src/fig_rq2_contrasts.py`) | Results, RQ2 (key figure) |
| Viva deck (final, 15 + backup slides) and narrative guide | `defence/Heterophily_AML_Final_Viva_UG.pptx`, `defence/Viva_Narrative_Guide.docx` | Source for chapter framing |

## 6. Key references used in the experiments

- Weber et al. (2019). Anti-money laundering in Bitcoin: experimenting with graph convolutional networks. (Elliptic)
- Altman et al. (2023). Realistic synthetic financial transactions for anti-money laundering models. (AMLworld)
- Rossi et al. (2023). Edge directionality improves learning on heterophilic graphs. (DirGNN)
- Chen et al. (2024). Exploiting neighbor effect: conv-agnostic GNN framework for graphs with heterophily. (CAGNN)
- Platonov et al. (2023). Characterizing graph datasets for node classification: homophily–heterophily dichotomy and beyond. (adjusted homophily)
- Egressy et al. (2024). Provably powerful graph neural networks for directed multigraphs. (Multi-GNN; to be added to the comparison)
- GCPAL (2024). Graph contrastive pretraining for anti-money laundering. Int. J. Computational Intelligence Systems 17:307.
