# Chapter 2 (Literature review): plan and source list

Started 2026-11-26. ✔ = existence and key claim verified on the web on 2026-11-26; ○ = cited in the proposal or the
Project's files, not re-checked here; ? = to find. Read every ✔/○ paper you cite yourself before writing about it.

## 2.1 Proposed structure (≈ 25–35 pages, ≈ 30–40 references)

1. **Money laundering and AML practice:** stages (placement, layering, integration), rule-based monitoring and its
   alert burden, why networks matter. → motivates graph methods.
2. **Graph learning for AML and financial fraud:** datasets (Elliptic, Elliptic++, AMLworld), GNN approaches,
   tree-model baselines, what the reviews conclude.
3. **Heterophily in GNNs:** definitions and metrics (edge/node/class/adjusted homophily), why message passing suffers,
   model families (ego/neighbour separation, higher-order, spectral filters, adaptive weighting).
4. **Heterophily in fraud graphs specifically:** camouflage, spectral "right-shift", edge pruning.
5. **Directed graph neural networks:** spectral (magnetic Laplacian), spatial (separate in/out aggregation), node-level
   directional weighting. **Position NADir here, with NDDGNN and DHGNN as the closest prior work.**
6. **Evaluation practice:** temporal splits and leakage, class imbalance, PR-AUC vs ROC-AUC, seed variance.
7. **Synthesis and gap:** a comparison matrix (heterophily-aware × direction-aware × node-adaptive × AML-evaluated),
   ending in the research questions.

## 2.2 Sources found

### AML and fraud with graphs
- ✔ Deprez, B., Vanderschueren, T., Baesens, B., Verdonck, T., & Verbeke, W. (2024/2025). *Network Analytics for
  Anti-Money Laundering: A Systematic Literature Review and Experimental Evaluation.* arXiv:2405.19383; INFORMS J. Data
  Science, doi 10.1287/ijds.2024.0042. Reviews 97 papers; experiments on Elliptic find GNNs give the best results.
  **Key anchor for 2.2.**
- ✔ Cheng, D., Zou, Y., Xiang, S., & Jiang, C. (2025). *Graph neural networks for financial fraud detection: a review.*
  Front. Comput. Sci. 19(9): 199609, doi 10.1007/s11704-024-40474-y.
- ✔ Deprez, B., Wei, W., Verbeke, W., Baesens, B., Mets, K., & Verdonck, T. (2025). *Advances in Continual Graph Learning
  for Anti-Money Laundering Systems: A Comprehensive Review.* arXiv:2503.24259. Useful for the concept-drift discussion
  (your Elliptic step-43 collapse).
- ✔ Egressy, B., von Niederhäusern, L., Blanuša, J., Altman, E., Wattenhofer, R., & Atasu, K. (2024). *Provably
  Powerful Graph Neural Networks for Directed Multigraphs.* AAAI 2024, 11838–11846, doi 10.1609/aaai.v38i10.29069.
  Port numbering, ego IDs, reverse message passing; up to +30% minority-class F1 on AML transaction detection.
  **Explain why your account-level results aren't comparable.**
- ✔ Elmougy, Y., & Liu, L. (2023). *Demystifying Fraudulent Transactions and Illicit Nodes in the Bitcoin Network for
  Financial Forensics.* KDD 2023, doi 10.1145/3580305.3599803 (Elliptic++).
- ○ Weber et al. (2019) (Elliptic); Altman et al. (2023) (AMLworld); Lu & Wang (2024) (GCPAL, in Project files).
- ? 2–3 recent account-level AML GNN papers on AMLworld (search: "AMLworld node classification", "IBM AML dataset GNN account").

### Heterophily
- ✔ Zhu, J., Yan, Y., Zhao, L., Heimann, M., Akoglu, L., & Koutra, D. (2020). *Beyond Homophily in Graph Neural
  Networks: Current Limitations and Effective Designs.* NeurIPS 2020 (H2GCN). Ego/neighbour separation, higher-order
  neighbourhoods; MLPs can beat GNNs under heterophily. **Directly relevant to your Elliptic result.**
- ✔ Zheng, X., Wang, Y., Liu, Y., Li, M., Zhang, M., Jin, D., Yu, P. S., & Pan, S. *Graph Neural Networks for Graphs
  with Heterophily: A Survey.* arXiv:2202.07082 (v4, 2026). Taxonomy; links heterophily to fraud/anomaly detection.
- ✔ Gong, C.-H., Cheng, Y., Yu, J.-X., Xu, C., Shan, C.-H., Luo, S.-Q., & Li, X. (2025). *A survey on learning from graphs
  with heterophily: recent advances and future directions.* Front. Comput. Sci., doi 10.1007/s11704-025-41059-z. (In docs/papers.)
- ○ Lim et al. (2021); Ma et al. (2022); Platonov et al. (2023) (adjusted homophily); Chen et al. (2024) (CAGNN);
  Chen et al. (2022); Xiao et al. (2023).
- ? GPR-GNN (Chien et al., ICLR 2021) and FAGCN (Bo et al., AAAI 2021): standard baselines examiners expect named.

### Heterophily in fraud graphs
- ✔ Xu, F., Wang, N., Wu, H., Wen, X., Zhao, X., & Wan, H. (2024). *Revisiting Graph-Based Fraud Detection in Sight of
  Heterophily and Spectrum* (SEC-GFD). AAAI 2024. Fraud graphs are inherently heterophilic and imbalanced.
- ✔ (via surveys) BWGNN (Tang et al., 2022, spectral "right-shift"), GHRN, PC-GNN (Liu et al., 2021), CARE-GNN
  (Dou et al., 2020). Locate the original papers.
- ✔ GADBench (Tang et al., 2023), arXiv:2306.12251: benchmark showing strong tree baselines in supervised graph anomaly
  detection. **Supports your RF-on-Elliptic finding.** (Confirm the claim when you read it.)
- ○ Wu et al. (2023) (SplitGNN).

### Directed GNNs (closest prior work)
- ✔ Zhang, X., He, Y., Brugnone, N., Perlmutter, M., & Hirn, M. (2021). *MagNet: A Neural Network for Directed
  Graphs.* NeurIPS 2021. Spectral, magnetic Laplacian.
- ✔ Rossi, E., et al. (2023). *Edge Directionality Improves Learning on Heterophilic Graphs* (Dir-GNN). LoG 2023.
  Separate in/out aggregation with independent parameters.
- ✔ **Huang, J., Mo, Y., Hu, P., Shi, X., Yuan, S., Zhang, Z., & Zhu, X. (2024). *Exploring the Role of Node Diversity
  in Directed Graph Representation Learning* (NDDGNN). IJCAI 2024, doi 10.24963/ijcai.2024/229.** Separate in/out
  aggregation fused with **per-node weights** driven by in/out Dirichlet energy and degree embeddings. **Closest to
  NADir's mechanism; must be cited and discussed.**
- ✔ **Zhang, A., Xu, J., Lan, M., Xiang, S., & Ke, Y. (2025). *Directed Homophily-Aware Graph Neural Network* (DHGNN).
  arXiv:2505.22362; Information Fusion.** Separate forward/backward encoders, per-node resettable gating, softmax-weighted
  directional fusion; general benchmarks only, no financial data. **Also close; cite and discuss.**
- ? DiGCN (Tong et al., NeurIPS 2020); confirm the reference.

### Evaluation practice
- ? Temporal leakage in graph benchmarks; PR-AUC under imbalance (e.g. Saito & Rehmsmeier, 2015); seed variance and
  significance in ML comparisons.

## 2.2b The user's own papers

39 PDFs in `docs/papers/`, catalogued with priorities and section mapping in `docs/papers/CATALOG.md` (13 core, 15 useful,
11 peripheral), plus a list of papers still to download.

## 2.3 Consequence for the thesis's novelty claim

Per-node weighting of in- vs out-neighbours is **not** new in general (NDDGNN 2024; DHGNN 2025). Neither was evaluated on
AML or financial data. The defensible novelty: (1) the first direction-aware homophily analysis of AML graphs, with
controls for label-induced homophily; (2) the first controlled, variance-aware test of directional and node-adaptive
aggregation on AML benchmarks; (3) a negative result that bounds where such mechanisms help. NADir is the instrument
for that test, not the contribution by itself.
