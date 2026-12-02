# Session log

One entry per working session, newest at the bottom. Each session has an ID (`S01`, `S02`, …) that also goes in
the subject line of the commit(s) made at the end of that session, so sessions and commits can be matched:

```
git log --oneline --grep "\[S01\]"      # commits belonging to session S01
```

After committing, fill in the commit hash (`git log -1 --format=%h`) in the index and in the session entry.
Detailed, timestamped reasoning for every step lives in [`REPRO_LOG.md`](REPRO_LOG.md); this file is the short tally.

## Index

| Session | Date (UTC) | Focus | Commit(s) |
|---|---|---|---|
| S01 | 2026-11-25 | Pipeline, direction analysis, baselines + NADir on Elliptic | `e0542e3`, `3e37f4f` (untagged) |
| S02 | 2026-11-25 | AMLworld account classification, GPU setup, Elliptic 5-seed replication | `38aa079` (untagged; amended from `b3843b9`) |
| S03 | 2026-11-26 | 5-seed AMLworld, two-level bootstrap, node-gate test (negative), findings revised | `0521700` |
| S04 | 2026-11-26 | Defence decks + Q&A, glossary, literature plan, novelty correction (NDDGNN, DHGNN) | `c81e79b` |
| S05 | 2026-11-26 → 28 | UG-template viva deck, narrative guide, AMLworld RQ1 figure, RQ2 contrast figure, Elliptic contrasts; defence passed | `0d23a54` |

---

## S01 — 2026-11-25, 10:53–14:10 UTC

**Goal:** Test whether heterophily in AML transaction graphs depends on edge direction, and whether a node-adaptive
directional GNN (NADir) exploits it. Time-boxed to a few hours, so Elliptic only.

**Done**
- Set up the repo: `src/` pipeline, `requirements.txt` (pinned), `.gitignore` (data, caches, `.venv/` excluded).
- Loaded Elliptic from the three Kaggle zips in `data/elliptic/`; counts verified against the published statistics
  (203,769 nodes, 234,355 edges, 4,545 illicit, 42,019 licit).
- Stage 2, direction-aware homophily (`src/homophily.py`): illicit h_in 0.663 vs h_out 0.521; edge-flip permutation
  test p < 0.001. Gap holds in both the train and test periods.
- Stage 3/4, models (`src/models.py`, `src/train.py`): RF, MLP, GCN, GAT, SAGE, DirGNN and a 2×2 ablation
  (directed/undirected × global/node gate), with NADir = directed + node gate. Temporal split 1–29 / 30–34 / 35–49;
  2 feature sets × 10 models × 3 seeds = 60 runs.
- Results: NADir does not beat the baselines (LF PR-AUC 0.738 vs MLP 0.739, CAGNN-style 0.749; on AF it is among the
  worst, while RF is best at 0.764). Gates down-weight neighbourhoods for illicit nodes.
- Figures (`src/figures.py`): `fig_direction_homophily`, `fig_model_prauc` (PNG + PDF).
- Reproducibility log started (`docs/REPRO_LOG.md`, 14 dated entries), including the deviations
  (3 seeds instead of 5, no tuning) and the thread-count non-determinism on AF.

**Files added**
`src/{data,homophily,models,train,summarize,figures}.py`, `requirements.txt`, `.gitignore`,
`docs/REPRO_LOG.md`, `docs/SESSIONS.md`, `docs/CONTEXT.md`, `CLAUDE.md`,
`results/{homophily.md,homophily.json,runs.csv,gates.csv,summary.md,train.log}`,
`results/fig_{direction_homophily,model_prauc}.{png,pdf}`.
Not committed: `data/` (raw Kaggle zips; get them from Kaggle `ellipticco/elliptic-data-set`).

**Decisions**
- Elliptic only; AMLworld deferred until the task definition is settled (transaction vs account labels).
- PR-AUC as the primary metric; F1 at the val-tuned threshold and at 0.5 both reported.
- Clipping heavy-tailed features was tried as a sensitivity check only, not adopted.

**Open / next session**
- Decide the AMLworld task (edge classification vs derived account labels), then rerun Stages 2–4 there.
- Add Multi-GNN (Egressy et al., 2024) as a baseline/literature comparison.
- If time allows: 5 seeds, small hyperparameter search, DirGNN α ∈ {0, 0.5, 1}.

**Environment:** results produced on Linux, Python 3.13.18, CPU (2 threads). Local machine: Windows, Python 3.14.7, `.venv`.

**Commit:** `e0542e3` (initial commit), `3e37f4f` (session-1). Subjects lack the `[S01]` tag.

---

## S02 — 2026-11-25, 14:24–22:10 UTC

**Goal:** Test the direction hypothesis and NADir on AMLworld HI-Small, where graph structure matters, as account
(node) classification.

**Done**
- Decided the task: account classification; labels per window, rule `any` (sent or received laundering) and rule `sender`.
- Data profile → design: dropped 11–18 Sep (end-of-data artifact: 655 of 1,108 transactions laundering); whole-day windows
  train 1–6 / val 7–8 / test 9–10 Sep, each its own graph; 31 per-account features from the window's own transactions.
- Stage 2 on AMLworld: excluding laundering edges, h_in > h_out in all 6 rule × window cases (same sign as Elliptic, small);
  near-zero adjusted homophily; illicit out-degree 13–42 vs ~1.
- Moved compute to the user's laptop GPU (T600 4 GB): fixed venv pip, installed torch 2.15.0+cu132; added `--device` to both trainers.
- Ran 60 AMLworld runs (10 models × 2 rules × 3 seeds) and 100 Elliptic runs (5 seeds) on GPU.
- Analysis: graph ×3–4 over MLP/RF on AMLworld; under `any` NADir is best (seed-avg PR-AUC 0.218) and top on all 8 laundering
  patterns, direction helps significantly in 2 of 3 contrasts, but NADir ≈ Dir-Global (node gate n.s.). Under `sender`,
  undirected global gate is best. Elliptic 5-seed run confirms S01.
- Wrote `docs/FINDINGS.md`: thesis-ready findings by chapter, claims register, limitations, figure map.

**Files added/changed**
`src/{amlworld,aml_homophily,train_aml,aml_analysis}.py` (new); `src/{train,summarize,figures}.py` (device option,
AMLworld support); `results_aml/{homophily,summary,analysis}.md`, `homophily.json`, `analysis.json`, `runs.csv`, `gates.csv`,
`fig_aml_{prauc,patterns}.{png,pdf}`; `results_gpu5/{runs.csv,gates.csv,summary.md}`; `docs/{REPRO_LOG,CONTEXT,SESSIONS,FINDINGS}.md` (FINDINGS new);
`.gitignore` (adds `results_aml_smoke/`, `results_aml/probs_*.npy`).
Not committed: `data/amlworld/` (raw data and `_cache/` transfer parts), `results_aml/probs_*.npy` (85 MB, regenerable).

**Decisions**
- Account classification, not transaction classification. Report both label rules; `any` as primary is still to be justified (CONTEXT §6).
- Homophily reported with and without laundering edges (labelling-rule artifact).
- RF settings adapted to 31 features (100 trees, balanced_subsample, min_samples_leaf 2).
- S01 CPU results stay the Elliptic reference; GPU runs are logged as replications.

**Open / next session**
- Test the node gate properly: 5 seeds on AMLworld, maybe a small tuning sweep; decide the framing (direction vs node gate).
- Explain the `sender` behaviour (gate collapse, direction hurting global gates).
- Add Multi-GNN to the literature comparison; start the methods chapter.

**Environment:** Windows 11, i7-12700H, 32 GB, NVIDIA T600 Laptop 4 GB (driver 596.52), Python 3.14.7, torch 2.15.0+cu132.
Analysis scripts run in the cloud workspace (Linux, Python 3.13.18, CPU).

**Commit:** `38aa079` (session 2, amended; the pre-amend hash `b3843b9` no longer exists on the branch). Subject lacks the `[S02]` tag.

---

## S03 — 2026-11-25 22:58 – 2026-11-26 07:20 UTC

**Goal:** Settle whether NADir's node-adaptive gate beats a global directional gate (CONTEXT §6, S02 items 1–2).

**Done**
- Pre-registered a decision rule before new results (REPRO_LOG 23:00 entry).
- Extended `src/aml_analysis.py` with a two-level paired bootstrap (seeds + test accounts) and per-seed paired differences.
- User ran seeds 3–4 for all 10 models × 2 rules on GPU, giving 5 seeds per model (100 AMLworld runs).
- Result: graph vs no graph robust under `any` (+0.13 PR-AUC, 5/5 seeds); **no direction or node-gate contrast is
  significant** with training variance included; node gate not beneficial by the pre-registered rule. S02's
  "direction helps significantly" withdrawn. NADir remains best point estimate and top on all 8 patterns (`any`).
- Fixed Windows issues: UTF-8 for all written/printed text (cp1252 crash); `matplotlib==3.11.2` added to requirements.
- Corrected the S02 commit hash after the user's amend (`38aa079`).
- Revised `docs/FINDINGS.md` (summary, §1.5, §2.4, §2.5, claims register, limitations) and `docs/CONTEXT.md`.

**Files changed**
`src/aml_analysis.py` (two-level bootstrap, UTF-8); `src/{aml_homophily,homophily,summarize,figures}.py` (UTF-8 only);
`requirements.txt` (+matplotlib); `results_aml/{runs.csv,gates.csv,analysis.md,analysis.json,summary.md}` (5 seeds);
`results_aml/fig_aml_*` (to regenerate); `docs/{REPRO_LOG,FINDINGS,CONTEXT,SESSIONS}.md`.

**Decisions**
- Primary inference for model comparisons = two-level bootstrap CI; test-only CI reported for transparency only.
- Node gate judged not beneficial (pre-registered rule).
- Contribution reframed toward analysis + controlled ablation + interpretable gate (CONTEXT §6.1), pending agreement.

**Open / next session**
- Agree on the thesis framing; decide whether to run a pre-registered tuning sweep; justify the primary label rule.
- Start writing the methods and results chapters from FINDINGS.md.

**Environment:** same as S02 (Windows, T600, torch 2.15.0+cu132; analysis on the user's CPU).

**Commit:** `0521700` (`[S03] 5-seed AMLworld + two-level bootstrap: …`). First tagged commit: `git log --grep "\[S03\]"` finds it.


## S04 — 2026-11-26 — Defence preparation, glossary, literature plan, novelty correction

**Done**
- Two defence decks (pptx and a Slides export), with speaker notes (`defence/SPEAKER_NOTES.md`).
- `docs/DEFENCE_QA.md` with likely examiner questions.
- Abstract drafts.
- `docs/GLOSSARY.md`; `docs/LIT_REVIEW_PLAN.md`; `docs/papers/CATALOG.md` (39 PDFs classified).
- Found NDDGNN (IJCAI 2024) and DHGNN (2025). Both already weight in/out neighbours per node, so the novelty claim was narrowed to AML-specific evidence across the decks, the Q&A and FINDINGS.
- Rejected a candidate GitHub dataset: not a payment network, weak labels, no licence, ethics concerns.

**Commit:** `c81e79b` (`[S04] Glossary; literature plan; novelty correction …`). The catalogue was not included and is added in S05.

## S05 — 2026-11-26 to 2026-11-28 — Final viva deck on the UG template; defence passed

**Done**
- Filled the department template: `defence/Heterophily_AML_Final_Viva_UG.pptx`, 15 slides plus a backup, with speaker notes. It went through six iterations:
  - registered defence title;
  - separate AMLworld and Elliptic baseline tables;
  - architecture and NADir-layer slides with big-O cost;
  - Elliptic and AMLworld RQ1 figures side by side;
  - an RQ2 controlled-comparisons slide.
- `defence/Viva_Narrative_Guide.docx`: what, why and how for every slide, plus transitions.
- New figures:
  - `src/fig_aml_direction.py` → `results_aml/fig_aml_direction.*`.
  - `src/fig_rq2_contrasts.py` → `results_aml/fig_rq2_contrasts.*` and `results_gpu5/contrasts_elliptic.json`. These are new Elliptic seed-level contrasts; none is significant.
- Complexity of NADir: O(n·d² + m·d) per layer, i.e. linear in graph size and the same order as GraphSAGE. Measured runtime is 315 s vs 46 s per AMLworld run.
- Corrected a gate-weight attribution:
  - "illicit up-weight incoming" holds for AMLworld `any` only.
  - Under `sender`, illicit accounts up-weight outgoing.
  - On Elliptic, illicit nodes rely on their own features.
- **The final viva defence passed (2026-11-27).**

**Files changed**
- `src/fig_aml_direction.py`, `src/fig_rq2_contrasts.py`
- `results_aml/fig_{aml_direction,rq2_contrasts}.*`, `results_gpu5/contrasts_elliptic.json`
- `defence/{Heterophily_AML_Final_Viva_UG.pptx, Viva_Narrative_Guide.docx, UG_viva_template.pptx}`
- `docs/{REPRO_LOG,FINDINGS,CONTEXT,LIT_REVIEW_PLAN,SESSIONS}.md`, `docs/papers/CATALOG.md`
- `.gitignore`: `docs/papers/*.pdf`, `defence/archive/`

**Decisions**
- Present RQ2 through controlled contrasts, not model tables alone.
- Keep the novelty claim at "AML evidence", not "new mechanism".

**Open / next session**
- Thesis writing, in the order of CONTEXT §6a.
- Optional pre-registered tuning sweep.
- Download the missing papers listed in CATALOG.md.

**Commit:** `0d23a54` (`[S05] UG viva deck and narrative guide; …`).
