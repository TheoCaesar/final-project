# Project context — read this first

Start-of-session briefing for anyone (human or AI assistant) resuming work on this repo.
Keep it current: update **Status** and **Open questions** at the end of every session. Last updated: 2026-11-25 (S02).

## 1. What this project is

MSc thesis, Department of Computer Science, University of Ghana (Data Intelligence & Swarm Analytics Lab).
Supervisor: Prof. Justice Kwame Appati.
Title: **Heterophily-Aware GNNs for Money Laundering Detection**: node-adaptive directional aggregation on AML
transaction graphs.

**Research question:** Does heterophily in AML transaction graphs depend on edge direction, i.e. do illicit nodes'
incoming and outgoing neighbourhoods differ? If so, does letting each node weight its own features, its in-neighbours
and its out-neighbours separately (NADir) improve illicit-node detection over undirected and globally-weighted
directional GNNs?

**Guiding principle (from the research brief):** optimise for a rigorously explained finding, not for a novel model.
Do not overclaim. If evidence contradicts the hypothesis, report it and pivot.

## 2. Status (end of S02, 2026-11-25)

| Stage | State | Key result |
|---|---|---|
| 1 Literature verification | partial | Key refs: CAGNN (Chen et al. 2024), DirGNN (Rossi et al. 2023), GCPAL / AMLworld, Weber et al. 2019. Multi-GNN (Egressy et al. 2024) still to be added. |
| 2 Direction analysis, Elliptic | **done** | Illicit h_in 0.663 vs h_out 0.521; p < 0.001; holds in train and test periods. |
| 2 Direction analysis, AMLworld | **done** | Excluding laundering edges: h_in > h_out in all 6 rule×window cases (p < 0.005), same sign as Elliptic but tiny (h_in ≤ 0.14). Near-zero adjusted homophily. Out-degree 13–42 vs ~1 is the big directional signal. |
| 3/4 Elliptic | **done** (3 seeds CPU + 5 seeds GPU) | Graph adds little; NADir ≈ baselines (LF 0.725–0.738 vs MLP 0.735–0.739); AF: RF best (0.764). |
| 3/4 AMLworld HI-Small, accounts | **done** (3 seeds GPU, 2 label rules) | Graph ×3–4 over MLP/RF. Rule `any`: NADir best (seed-avg PR-AUC 0.218, ROC 0.936), direction helps (NADir−CAGNN +0.028, DirGNN−SAGE +0.025, CIs > 0), but NADir ≈ Dir-Global (+0.002, n.s.). Rule `sender`: Undir-Global best (0.222); direction mixed. NADir top recall on all 8 laundering patterns under `any`. |

Current framing: *direction-dependent heterophily exists on both datasets. Directional aggregation helps where structure
matters (AMLworld, label = sent or received), not on Elliptic. The node-adaptive gate on its own is not shown to add
value over a global directional gate; its gates are class-interpretable.* Do not claim NADir is SOTA, or that the
node gate is the source of the gains.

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

1. **Is the node gate worth it?** NADir ≈ Dir-Global on AMLworld (`any`), and NADir is 3–5× slower. Options: more
   seeds/tuning to test the gap, or reframe the contribution as directional aggregation plus interpretable gates.
2. **Seed variance:** NADir per-seed sd is large (0.043 PR-AUC on `any`). Run 5 seeds on AMLworld before final claims.
3. **Label rule:** under `sender` the node gate collapses in the undirected variant (CAGNN-style gate_self ≈ 0.97) and
   direction hurts global-gate models. Explain this, or justify `any` as the primary rule.
4. Multi-GNN (Egressy et al., 2024) in the literature comparison; note our features are node aggregates, not edge features.
5. Optional robustness: LI-Small (low illicit ratio); hyperparameter search; DirGNN α ∈ {0, 0.5, 1}.
6. Thesis writing: methods chapter (data, labels, split, artifacts handled) can start now; results chapter has
   figures `fig_direction_homophily`, `fig_model_prauc`, `fig_aml_prauc`, `fig_aml_patterns`.

## 7. Quick commands

```
python src\homophily.py --raw data\elliptic --out results --perms 1000
python src\train.py --raw data\elliptic --out results --seeds 0,1,2 --features LF,AF --epochs 200 --patience 25 --threads 2
python src\summarize.py --out results
python src\figures.py --out results
python src/train_aml.py --raw data/amlworld --rule any --device cuda      # then --rule sender
python src/aml_analysis.py --res results_aml
python src/summarize.py --out results_aml && python src/figures.py --out results_aml --aml
```
