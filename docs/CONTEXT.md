# Project context — read this first

Start-of-session briefing for anyone (human or AI assistant) resuming work on this repo.
Keep it current: update **Status** and **Open questions** at the end of every session. Last updated: 2026-11-28 (S05).

## 1. What this project is

MSc thesis, Department of Computer Science, University of Ghana (Data Intelligence & Swarm Analytics Lab).
Supervisor: Prof. Justice Kwame Appati.
Title: **Heterophily-Aware GNNs for Money Laundering Detection**: node-adaptive directional aggregation on AML
transaction graphs.
Defence title (registered for the viva, 2026-11-27): **Direction-Dependent Heterophily in AML Graphs**. Use this on all defence material.

**Research question:** Does heterophily in AML transaction graphs depend on edge direction, i.e. do illicit nodes'
incoming and outgoing neighbourhoods differ? If so, does letting each node weight its own features, its in-neighbours
and its out-neighbours separately (NADir) improve illicit-node detection over undirected and globally-weighted
directional GNNs?

**Guiding principle (from the research brief):** optimise for a rigorously explained finding, not for a novel model.
Do not overclaim. If evidence contradicts the hypothesis, report it and pivot.

## 2. Status (end of S05, 2026-11-28)

**Final viva defence passed on 2026-11-27** (deck: `defence/Heterophily_AML_Final_Viva_UG.pptx`). Next phase: thesis writing (§6a).

| Stage | State | Key result |
|---|---|---|
| 1 Literature verification | partial | Key refs: CAGNN (Chen et al. 2024), DirGNN (Rossi et al. 2023), GCPAL / AMLworld, Weber et al. 2019. Multi-GNN (Egressy et al. 2024) still to be added. |
| 2 Direction analysis, Elliptic | **done** | Illicit h_in 0.663 vs h_out 0.521; p < 0.001; holds in train and test periods. |
| 2 Direction analysis, AMLworld | **done** | Excluding laundering edges: h_in > h_out in all 6 rule×window cases (p < 0.005), same sign as Elliptic but tiny (h_in ≤ 0.14). Near-zero adjusted homophily. Out-degree 13–42 vs ~1 is the big directional signal. |
| 3/4 Elliptic | **done** (3 seeds CPU + 5 seeds GPU) | Graph adds little; NADir ≈ baselines (LF 0.725–0.738 vs MLP 0.735–0.739); AF: RF best (0.764). |
| 3/4 AMLworld HI-Small, accounts | **done** (5 seeds GPU, 2 label rules, two-level bootstrap) | Graph ×3.4 over MLP/RF under `any` (robust, 5/5 seeds). NADir best point estimate (seed-avg 0.217) and top recall on all 8 patterns, but **no directed-vs-undirected or node-gate contrast is significant** once training variance is included. Pre-registered node-gate test: not beneficial. S02 "direction helps significantly" withdrawn. |

Current framing: *direction-dependent heterophily exists on both datasets, and graph structure matters on AMLworld.
Neither directional aggregation nor node-adaptive gating gives a statistically reliable gain over strong undirected
baselines; NADir is the best point estimate with interpretable gates.* Do not claim NADir, direction or the node gate
significantly improves detection.

## 3. Repo map

```
data/elliptic/            Kaggle zips (not in git): elliptic_txs_{classes,edgelist,features}.csv.zip
data/amlworld/            HI-Small_{Trans.csv,accounts.csv,Patterns.txt} (not in git)
src/data.py               loader → directed PyG graph; temporal split; standardisation; synthetic test data
src/homophily.py          Stage 2: in/out homophily, transition matrices, edge-flip permutation test
src/models.py             MLP/GCN/GAT/SAGE/DirGNN + NAMix layer (2×2 ablation; NADir = directed + node gate)
src/train.py              training/eval loop, resumable (skips runs already in runs.csv)
src/summarize.py          runs.csv → summary.md (mean ± sd)
src/figures.py            thesis figures (PNG + PDF)
src/amlworld.py           AMLworld loader → account graphs per day-window (train 1–6, val 7–8, test 9–10 Sep); label rules any/sender
src/aml_homophily.py      Stage 2 on AMLworld (all edges vs non-laundering edges)
src/train_aml.py          AMLworld training (same models/settings), --device cuda; saves probs_*.npy
src/aml_analysis.py       seed-averaged scores, paired bootstrap contrasts, recall per laundering pattern
results/                  Elliptic reference run (S01, CPU, 3 seeds): homophily, runs, gates, summary, figures
results_gpu5/             Elliptic replication (S02, GPU, 5 seeds)
results_aml/              AMLworld (S02, GPU): homophily, runs, gates, summary, analysis, fig_aml_*
docs/CONTEXT.md           this file: briefing
docs/FINDINGS.md          thesis-ready findings: results per RQ, claims register, limitations, figure map
docs/GLOSSARY.md          abbreviations and glossary (what each term means in this thesis)
docs/LIT_REVIEW_PLAN.md   chapter 2 structure and verified source list
docs/DEFENCE_QA.md        likely examiner questions with answers
docs/REPRO_LOG.md         detailed, timestamped log of every step and decision (append-only)
docs/SESSIONS.md          one short entry per session; session ID ↔ commit tag
```

## 4. Fixed experimental setup (change only with a REPRO_LOG entry)

- Edge direction: `txId1 → txId2` (funds flow). In-neighbours = sources, out-neighbours = destinations.
- Labels: illicit 1, licit 0, unknown −1 (unknown kept in graph, excluded from loss and metrics).
- Split: train steps 1–29, val 30–34, test 35–49. Elliptic has no cross-step edges, so training runs on exact
  time-window subgraphs.
- Feature sets: LF (93 local), AF (165 = local + 72 aggregated); z-scored on steps 1–34.
- Models: hidden 64, 2 layers, LayerNorm, dropout 0.5, Adam lr 0.01, wd 5e-4, ≤200 epochs, patience 25 on val PR-AUC,
  class-weighted CE. Seeds 0, 1, 2. `--threads 2`.
- Metrics: PR-AUC (primary), ROC-AUC, illicit F1/precision/recall at the val-tuned threshold and at 0.5,
  F1 before/after the dark-market shutdown (step 43).

## 5. Working conventions

- **Every session:** read this file → skim the latest entries of `REPRO_LOG.md` and `SESSIONS.md` → work →
  append dated sections to `REPRO_LOG.md` (`## YYYY-MM-DD HH:MM UTC — title`) → add the session entry to `SESSIONS.md`
  → update §2 and §6 here, and `FINDINGS.md` if a finding changed → commit with subject prefix `[Snn]`.
- REPRO_LOG is append-only; supersede decisions with a new entry, never edit old ones.
- New result folders for replications (`--out results_<tag>`), so `results/` stays the reference run.
- Environment: Windows, Python 3.14.7, `.venv` (torch 2.15.0+cu132, NVIDIA T600 4 GB; use `python -m pip`) (`python -m venv .venv`, `.venv\Scripts\activate`,
  `pip install -r requirements.txt`). Reference results were produced on Linux, Python 3.13.18, CPU.
- Known caveat: AF neural results change with CPU thread count (same seed: 0.51 vs 0.29 PR-AUC).

## 6. Open questions / next steps

1. **Thesis framing (decide next):** contribution = (a) direction-dependent heterophily analysis on two datasets, (b) a
   controlled 2×2 ablation showing where graph structure and direction do and do not help, (c) an interpretable
   directional gate. Not a new SOTA model.
2. Optional, could change the result: modest tuning (lr, hidden, epochs; NADir hit the 200-epoch cap in 2/5 seeds).
   Pre-register the grid before running.
3. Label rule: justify `any` as primary (or report both); explain MLP seed instability under `sender`.
4. Multi-GNN (Egressy et al., 2024) in the literature comparison; note our features are node aggregates, not edge features.
5. Optional robustness: LI-Small; DirGNN α ∈ {0, 0.5, 1}.
6. Thesis writing can start: methods (FINDINGS §1) and results (§2) are stable. Figures: `fig_direction_homophily`,
   `fig_model_prauc`, `fig_aml_prauc`, `fig_aml_patterns`.

## 6a. Thesis writing plan (after the 2026-11-27 defence)

| Order | Chapter | Source | Status |
|---|---|---|---|
| 1 | Methodology | FINDINGS §1, REPRO_LOG, `src/` | material ready; write prose, add hyperparameter table and NAMix equations, state softmax-gate deviation |
| 2 | Results | FINDINGS §2, `results*/summary.md`, `analysis.md`, 4 figures | material ready; full tables to appendix |
| 3 | Literature review | `docs/LIT_REVIEW_PLAN.md` | **main gap**: ~30–40 references; must discuss NDDGNN and DHGNN as closest prior work |
| 4 | Discussion | FINDINGS §3–4 + chapter 2 | needs interpretation against the literature |
| 5 | Introduction | proposal slides 3–11, FINDINGS §0a | rewrite contribution statement (AML evaluation, not mechanism novelty) |
| 6 | Conclusion | FINDINGS §0a, future work | material ready |
| 7 | Abstract | draft in chat 2026-11-26 (to be saved) | revise last to match the chapters |
| — | Ethics/data statement, reproducibility paragraph, appendices | REPRO_LOG, SESSIONS, requirements | assemble |

## 7. Quick commands

```
python src\homophily.py --raw data\elliptic --out results --perms 1000
python src\train.py --raw data\elliptic --out results --seeds 0,1,2 --features LF,AF --epochs 200 --patience 25 --threads 2
python src\summarize.py --out results
python src\figures.py --out results
python src/train_aml.py --raw data/amlworld --rule any --seeds 0,1,2,3,4 --device cuda      # then --rule sender
python src/aml_analysis.py --res results_aml
python src/summarize.py --out results_aml && python src/figures.py --out results_aml --aml
```
