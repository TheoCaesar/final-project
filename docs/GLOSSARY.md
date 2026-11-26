# Abbreviations and glossary

Personal reference: what each term means **in this thesis**. Where a term has a general meaning and a project-specific
one, both are given. Add terms as they come up; keep entries to one or two lines. Draft 2026-11-26.

## Abbreviations

| Abbreviation | Expansion | Note |
|---|---|---|
| AF | All features | Elliptic setting with all 165 features (93 local + 72 aggregated) |
| AML | Anti-money laundering | |
| AMLworld | IBM synthetic AML dataset (Altman et al., 2023) | We use HI-Small |
| CAGNN | Conv-Agnostic GNN (Chen et al., 2024) | Per-node self vs neighbour mixing, undirected |
| CI | Confidence interval | Here: 95% bootstrap intervals |
| CUDA | NVIDIA's GPU computing platform | torch 2.15.0+cu132 = built for CUDA 13.2 |
| DHGNN | Directed Homophily-Aware GNN (Zhang et al., 2025) | Closest prior work: per-node directional gating |
| DirGNN / Dir-GNN | Directed Graph Neural Network (Rossi et al., 2023) | Separate in/out aggregation, one global α |
| F1 | Harmonic mean of precision and recall | Reported for the illicit class |
| GAT | Graph Attention Network | Baseline |
| GCN | Graph Convolutional Network | Baseline |
| GCPAL | Graph Contrastive Pre-training for AML (Lu & Wang, 2024) | In Project files |
| GNN | Graph neural network | |
| GPU | Graphics processing unit | NVIDIA T600 Laptop, 4 GB |
| H1, H2 | Hypotheses 1 and 2 (proposal) | H1 structural (supported), H2 modelling (not supported) |
| H2GCN | Heterophily GNN of Zhu et al. (2020) | Literature, not run |
| HI / LI | High illicit / Low illicit | AMLworld variants by laundering ratio |
| LF | Local features | Elliptic setting with the 93 local features only |
| MLP | Multilayer perceptron | Feature-only neural baseline (no graph) |
| MPNN | Message-passing neural network | The general GNN family |
| Multi-GNN | Egressy et al. (2024) directed-multigraph GNN | Transaction-level AMLworld; not comparable |
| NADir | Node-Adaptive Directional aggregation | **The proposed model** (coined in this project) |
| NAMix | Node-Adaptive Mixing layer | Code name of the layer family behind the 2×2 ablation |
| NDDGNN | Node Diversity Directed GNN (Huang et al., 2024) | Closest prior work: per-node in/out fusion |
| PR-AUC | Area under the precision–recall curve | **Primary metric** (average precision) |
| PyG | PyTorch Geometric | GNN library used |
| RF | Random forest | Tree baseline |
| ROC-AUC | Area under the ROC curve | Secondary metric |
| RQ | Research question | RQ1–RQ3 |
| SAGE / GraphSAGE | Sample-and-aggregate GNN (Hamilton et al., 2017) | Undirected baseline |
| sd | Standard deviation | Across seeds |
| S01, S02… | Session 1, 2… | Working sessions; tags in commit messages |
| venv | Python virtual environment | `.venv` in the project folder |

## Glossary

### Money laundering
- **Placement, layering, integration:** the three classic stages: dirty money enters the system, is moved to obscure its
  origin, and re-enters the legitimate economy. Our RQ1 finding (illicit money arrives from illicit sources, leaves into
  licit ones) is consistent with layering and integration.
- **Illicit / licit / unknown:** Elliptic's labels. Unknown nodes stay in the graph but are never scored.
- **Laundering pattern (typology):** a recurring structure of laundering transactions. AMLworld's eight:
  - *fan-out*: one account pays many
  - *fan-in*: many pay one
  - *gather-scatter* and *scatter-gather*: combinations of the two
  - *cycle*: money returns to its source
  - *bipartite*: one group pays another
  - *stack*: layered bipartite
  - *random*: an irregular path
- **Dark market shutdown:** an event around Elliptic time step 43 after which every model's performance collapses
  (Weber et al., 2019). A case of concept drift.

### Graphs and homophily
- **Node / edge:** Elliptic: transaction / fund flow. AMLworld: account / payment (payer → payee).
- **In-neighbour / out-neighbour:** nodes that send to v (where its money came from) / nodes v sends to (where its money went).
- **Homophily / heterophily:** linked nodes tend to share / not share a class.
- **Edge homophily:** share of edges joining same-class nodes. Inflated when one class dominates.
- **Adjusted homophily** (Platonov et al., 2023): edge homophily corrected for chance agreement given class sizes and degrees;
  0 ≈ no more than chance. Elliptic 0.516; AMLworld ≈ 0.
- **h_in / h_out:** for a node, the share of its labelled in- / out-neighbours with the same label. "Illicit h_in" = averaged
  over illicit nodes.
- **Direction-dependent heterophily:** h_in ≠ h_out for a class. Our RQ1 finding.
- **Label-induced (mechanical) homophily:** homophily created by how labels were derived. Under AMLworld rule "any" both
  ends of a laundering payment are illicit by definition, so we also measure without those edges.
- **Fan-out degree:** number of distinct accounts a node pays. Illicit AMLworld accounts: 13–42 vs ≈ 1 for licit.

### Models and layers
- **Message passing / aggregation:** each node updates its representation from its neighbours' (here: the mean).
- **Ego / self message:** the node's own transformed features, kept separate from neighbour messages.
- **Gate:** weights deciding how much self, in- and out-messages count.
  - *Global gate*: one set of weights for all nodes.
  - *Per-node (node-adaptive) gate*: computed for each node from its messages and log-degrees.
  - *Softmax gate*: the weights sum to one; this is what NAMix uses.
  - *Sigmoid gates*: independent weights, as in the proposal. Not implemented: a stated deviation.
- **2×2 ablation:** {undirected, directed} × {global, per-node gate}: Undir-Global, CAGNN-style, Dir-Global, NADir.
  Comparing across a row isolates the gate; comparing down a column isolates direction.
- **Gate collapse:** the gate puts nearly all weight on self (≈ 0.97), so the graph is ignored. Seen in CAGNN-style under
  rule "sender".
- **Oversmoothing:** repeated averaging makes node representations indistinguishable. Worse under heterophily.
- **Dirichlet energy:** a measure of how much features differ across edges. NDDGNN uses it to set per-node weights.
- **Magnetic Laplacian:** complex-valued graph operator encoding direction in its phase (MagNet).

### Data handling
- **Temporal split:** train on earlier time, test on later. Elliptic: steps 1–29 / 30–34 / 35–49. AMLworld: 1–6 / 7–8 / 9–10 Sep.
- **Inductive (vs transductive):** test nodes are in a graph unseen during training. True for both datasets here.
- **Leakage:** test information reaching training. Prevented by temporal splits, train-only standardisation, never using the
  laundering flag as a feature, and dropping AMLworld's 11–18 Sep tail.
- **Tail artifact:** AMLworld's last days are mostly laundering (655 of 1,108 transactions); kept in, it would leak labels.
- **Label rule (AMLworld):** how account labels are derived from transaction flags.
  - *any*: the account sent or received laundering.
  - *sender*: the account sent laundering.
- **Window:** AMLworld time slice treated as its own graph.

### Training and evaluation
- **Class imbalance / base rate:** illicit accounts are 0.39% (rule "any") of the AMLworld test set; PR-AUC's chance level is about the base rate.
- **Class-weighted cross-entropy:** loss weighting illicit errors by #licit / #illicit.
- **Early stopping:** stop training when validation PR-AUC stops improving (patience 25, cap 200 epochs).
- **Threshold @val / @0.5:** F1 at a cut-off tuned on validation, or at 0.5.
- **Seed:** random initialisation of a run. 5 seeds per model on AMLworld.
- **Seed-averaged (ensemble) score:** average the 5 runs' predictions, then score once. Slightly higher than the per-seed mean.
- **Permutation (edge-flip) test:** reverse each edge with probability 0.5 to simulate "direction carries no class
  information"; compare the real h_out − h_in to that null.
- **Bootstrap:** resampling to estimate uncertainty.
  - *Test-only*: resamples test accounts.
  - *Two-level*: also resamples seeds, so the interval includes training variance. Used for inference.
- **Pre-registration:** fixing the decision rule before seeing results (REPRO_LOG 2026-11-25 23:00).
- **Significant (here):** the two-level 95% CI excludes 0.
- **Recall at a top-k budget:** flag the k highest-scored accounts (k = number of illicit test accounts); recall = share of
  a pattern's illicit accounts among them.

### Project workflow
- **REPRO_LOG:** timestamped, append-only record of every step and decision.
- **SESSIONS:** one entry per working session, linked to commits.
- **FINDINGS:** thesis-ready results and claims register (supported / not supported / open).
- **CONTEXT:** briefing to read at the start of each session.
- **Claims register:** list of what may and may not be claimed (FINDINGS §3).
