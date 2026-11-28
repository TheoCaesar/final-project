# Paper catalogue: `docs/papers/`

Built 2026-11-26 from each PDF's title page and abstract only; nothing here replaces reading the paper. Sections refer to the
chapter-2 structure in `docs/LIT_REVIEW_PLAN.md` (2.1 AML practice · 2.2 graph learning for AML · 2.3 heterophily ·
2.4 heterophily in fraud graphs · 2.5 directed GNNs · 2.6 evaluation practice).
Priority: **Core** = cite and discuss · Useful = cite for context · Peripheral = cite only if a point needs it.
"Confirm" = year or venue not visible on the first pages; take it from the paper before citing.

## Core (read first)

| # | Paper | Sect. | Why it matters for this thesis |
|---|---|---|---|
| 1 | Rossi et al. *Edge Directionality Improves Learning on Heterophilic Graphs* (Dir-GNN), LoG 2023, arXiv:2305.10498 | 2.5 | Main direction-aware baseline; shows treating graphs as directed raises effective homophily under heterophily |
| 2 | Chen et al. *Exploiting Neighbor Effect: Conv-Agnostic GNN Framework for Graphs With Heterophily* (CAGNN), IEEE TNNLS 35(10), 2024 | 2.3 | Per-node self/neighbour mixing; basis of the CAGNN-style variant |
| 3 | Gong, Cheng, Yu, Xu, Shan, Luo & Li. *A survey on learning from graphs with heterophily: recent advances and future directions*, Front. Comput. Sci., 2025, doi 10.1007/s11704-025-41059-z | 2.3 | Up-to-date taxonomy (500+ publications reviewed); anchor for the heterophily section |
| 4 | Lim et al. *New Benchmarks for Learning on Non-Homophilous Graphs*, arXiv:2104.01404 (2021) | 2.3 | Class-homophily metric; non-homophilous benchmarks |
| 5 | Luan et al. *Revisiting Heterophily for Graph Neural Networks*, arXiv:2210.07606 (NeurIPS 2022; confirm) | 2.3 | Critiques label-only homophily metrics; post-aggregation similarity. Supports reporting adjusted homophily |
| 6 | Xu et al. *Revisiting Graph-Based Fraud Detection in Sight of Heterophily and Spectrum* (SEC-GFD), AAAI 2024 | 2.4 | Fraud graphs are inherently heterophilic; closest fraud-specific heterophily method |
| 7 | Lu & Wang. *Graph Contrastive Pre-training for Anti-money Laundering* (GCPAL), IJCIS 17:307, 2024 | 2.2 | AML GNN with label scarcity; uses AMLworld HI-Small; positioning table row |
| 8 | Bellei et al. *The Shape of Money Laundering: Subgraph Representation Learning on the Blockchain with the Elliptic2 Dataset*, arXiv:2404.19109 (2024) | 2.2 | Elliptic2: laundering as subgraph "shapes"; complements account/transaction-level framing |
| 9 | Jensen, Ferwerda, Jørgensen, Jensen, Borg, Krogh, Jensen & Iosifidis. *A synthetic data set to benchmark anti-money laundering methods* (SynthAML), Scientific Data (confirm year) | 2.2, 2.6 | No real public bank data exists; synthetic data from a Danish bank (Spar Nord). Supports your data-choice argument |
| 10 | Jensen & Iosifidis. *Fighting Money Laundering With Statistics and Machine Learning*, IEEE Access, 2023, doi 10.1109/ACCESS.2023.3239549 | 2.1 | Bank-side AML review; client risk profiling vs suspicious-behaviour flagging; need for public data |
| 11 | Alarab & Prakoonwit. *Graph-Based LSTM for Anti-money Laundering: Experimenting Temporal Graph Convolutional Network with Bitcoin Data*, Neural Processing Letters 55:689–707, 2023 | 2.2, 2.6 | Temporal modelling on Elliptic; few studies use its temporal information. Relevant to your step-43 drift result |
| 12 | Ferretti, D'Angelo & Ghini. *Enhancing Anti-Money Laundering Frameworks: An Application of Graph Neural Networks in Cryptocurrency Transaction Classification*, IEEE Access, 2025, doi 10.1109/ACCESS.2025.3552240 | 2.2 | Recent GNNs on Bitcoin (Elliptic) classification; comparison point for your Elliptic results |
| 13 | Verlaan, S. *Powerful Graph Neural Networks for Money Laundering Pattern Detection*, MSc thesis, Utrecht University, 2024 | 2.2 | MSc-level work on AML pattern detection with expressive GNNs; useful comparator and a model for thesis structure (check its dataset/task before comparing numbers) |

## Useful

| # | Paper | Sect. | Note |
|---|---|---|---|
| 14 | Rocha-Salazar, Segovia-Vargas & Camacho-Miñano. *Money laundering and terrorism financing detection using neural networks and an abnormality indicator*, Expert Systems with Applications 169:114470, 2021 | 2.1 | KYC-based self- and group-comparison; non-graph ML baseline view |
| 15 | Oliveira, Sant'Anna & Ferreira. *Complex networks-based anomaly detection for financial transactions in anti-money laundering*, Forensic Sci. Int.: Digital Investigation 55:302005, 2025 | 2.2 | Network techniques + GNN anomaly detection, unsupervised evaluation |
| 16 | Fan et al. *Deep Learning Approaches for Anti-Money Laundering on Mobile Transactions: Review, Framework, and Directions*, arXiv:2503.10058 (2025) | 2.1–2.2 | Recent review incl. mobile money: relevant to a Ghana/Africa context paragraph |
| 17 | Nicholls, Kuppa & Le-Khac. *Financial Cybercrime: A Comprehensive Survey of Deep Learning Approaches…*, IEEE Access, 2021, doi 10.1109/ACCESS.2021.3134076 | 2.1 | Broad DL-for-financial-crime survey |
| 18 | Zheng, Xu & Chen. *Learn from Heterophily: Heterophilous Information-enhanced Graph Neural Network* (HiGNN), arXiv:2403.17351 (2024) | 2.3 | Uses each node's neighbour-label distribution; mentions FinTech graphs |
| 19 | Zheng, Zhang, Lee, Zheng, Wang & Pan. *Finding the Missing-half: Graph Complementary Learning for Homophily-prone and Heterophily-prone Graphs*, arXiv:2306.07608 (2023; confirm venue) | 2.3 | Homophily- vs heterophily-prone edges |
| 20 | Yan, Hashemi, Swersky, Yang & Koutra. *Two Sides of the Same Coin: Heterophily and Oversmoothing in Graph Convolutional Neural Networks*, arXiv:2102.06462 (ICDM 2022; confirm) | 2.3 | Links heterophily and oversmoothing; supports the "why averaging hurts" argument |
| 21 | Huang, Li, Huang, Chen & Zhang. *Revisiting the role of heterophily in graph representation learning: An edge classification perspective*, arXiv:2205.11322 (2022) | 2.3 | Is heterophily always harmful? Same group as NDDGNN's first author (check) |
| 22 | Asiri & Somasundaram. *Graph convolution network for fraud detection in bitcoin transactions*, Scientific Reports (confirm year) | 2.2 | GCN vs LR/LSTM/SVM/RF on Elliptic |
| 23 | Karim, Hermsen, Chala, de Perthuis & Mandal. *Scalable Semi-Supervised Graph Learning Techniques for Anti Money Laundering*, IEEE Access, 2024, doi 10.1109/ACCESS.2024.3383784 | 2.2 | Semi-supervised graph AML at scale |
| 24 | Gezici & Sefer. *PageRank-Based Unsupervised Deep Vertex Representations for Anti-Money Laundering Detection*, IEEE Access, 2025, doi 10.1109/ACCESS.2025.3634197 | 2.2 | Unsupervised vertex embeddings; rule-based false-positive burden |
| 25 | Venčkauskas, Grigaliūnas, Pocius, Brūzgienė & Romanovs. *Machine Learning in Money Laundering Detection Over Blockchain Technology*, IEEE Access, 2024, doi 10.1109/ACCESS.2024.3452003 | 2.1–2.2 | Layering via crypto; connects to your layering interpretation of RQ1 |
| 26 | Li, Zhang, Wang & Chen. *Transactional Network Analysis and Money Laundering Behavior Identification of Central Bank Digital Currency of China*, J. Social Computing 3(3):219–230, 2022 | 2.1–2.2 | Degree, density and modularity of laundering vs normal networks: structural evidence like your degree findings |
| 27 | Bakry, Alsharkawy, Farag & Raslan. *Automatic suppression of false positive alerts in anti-money laundering systems using machine learning*, J. Supercomputing 80:6264–6284, 2024 | 2.1 | Alert burden of rule-based AML; motivates ML |
| 28 | Ajagbe, Majola & Mudali. *Comparative analysis of machine learning algorithms for money laundering detection*, Discover Artificial Intelligence 5:144, 2025 | 2.1 | Classical ML comparison (XGBoost, RF, Isolation Forest…); African authorship, useful for regional context |

## Peripheral (self-supervised, NAS, graph-level or tangential)

| # | Paper | Note |
|---|---|---|
| 29 | Koo, Park & Yoon. *A Suspicious Financial Transaction Detection Model Using Autoencoder and Risk-Based Approach*, IEEE Access, 2024 | Non-graph autoencoder AML |
| 30 | Gadimov & Birihanu. *Real-time suspicious detection framework for financial data streams*, Int. J. Inf. Technol., 2025 | Source of the rejected dataset (REPRO_LOG 14:55); cite only as a data-scarcity example |
| 31 | Zheng et al. *Auto-HeG: Automated Graph Neural Network on Heterophilic Graphs*, arXiv:2302.12357 (2023) | Architecture search under heterophily |
| 32 | He et al. *Contrastive Learning Meets Homophily: Two Birds with One Stone* (confirm venue) | Graph contrastive learning + homophily (context for GCPAL) |
| 33 | Xiao, Chen, Guo, Zhuang & Wang. *Decoupled Self-supervised Learning for Non-Homophilous Graphs* (DSSL), arXiv:2206.03601 | Self-supervised, heterophily |
| 34 | Yang & Mirzasoleiman. *Graph Contrastive Learning under Heterophily via Graph Filters*, arXiv:2303.06344 | Self-supervised, heterophily |
| 35 | Zhuo et al. *Improving Graph Contrastive Learning via Adaptive Positive Sampling*, CVPR 2024 | Self-supervised |
| 36 | Papachristou et al. *GLINKX: A Scalable Unified Framework for Homophilous and Heterophilous Graphs*, arXiv:2211.00550 | Scalable shallow method |
| 37 | Bi et al. *Make Heterophily Graphs Better Fit GNN: A Graph Rewiring Approach*, arXiv:2209.08264 | Rewiring |
| 38 | Tiwari, Tosniwal & Raman. *Revisiting Heterophily in GCNs by Learning Representations Across Topological and Feature Spaces*, arXiv:2211.00565 | Feature-space graphs |
| 39 | Yang, Medya & Ye. *Incorporating Heterophily into Graph Neural Networks for Graph Classification* (IHGNN), arXiv:2203.07678 | Graph-level task, not node-level |

(Rows 1 and 2 also exist in the claude.ai Project's files.)

## Still missing from `docs/papers/` (find and download)

Directly needed for this thesis:
- **Huang et al. (2024)** NDDGNN, IJCAI: closest prior work.
- **Zhang et al. (2025)** DHGNN, arXiv:2505.22362: closest prior work.
- **Weber et al. (2019)**: Elliptic.
- **Altman et al. (2023)**: AMLworld.
- **Egressy et al. (2024)**: Multi-GNN.
- **Platonov et al. (2023)**: adjusted homophily.
- **Zhu et al. (2020)**: H2GCN.
- **Deprez et al. (2024/2025)**: network analytics for AML, systematic review.
- **Zhang et al. (2021)**: MagNet.
- **Elmougy & Liu (2023)**: Elliptic++.
- Optional: Chien et al. (2021) GPR-GNN; Bo et al. (2021) FAGCN; Tang et al. (2022) BWGNN; Tang et al. (2023) GADBench.

## Observations for the review

- The uploads are strong on **heterophily** and **AML in general**, but thin on **directed GNNs**. Only Dir-GNN is there,
  so add NDDGNN, DHGNN and MagNet.
- Several AML papers (#10, #9, #8, #26) give you **independent support** for two of your arguments: real networked AML
  data is scarce, and laundering has distinctive network structure.
- #11 (temporal GCN on Elliptic) and the step-43 drift literature give the **discussion chapter** context for your
  Elliptic negative result.
- Nine papers (#31–39) are self-supervised or graph-level work. Keep at most a paragraph on them, or leave them out.
