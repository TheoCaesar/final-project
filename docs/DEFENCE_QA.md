# Defence Q&A — likely questions and answers

Prepared 2026-11-26 for the MSc final defence. Answers are short enough to say aloud (≈ 30–60 s each).
Every number comes from `docs/FINDINGS.md`; section references in brackets. Rule of thumb: answer, give the number,
name the limitation, stop.

---

## A. The core result

**1. Your model doesn't beat the baselines. Why should we accept this as an MSc contribution?**
The thesis set out to test a premise and a model, not to assume them. The premise holds: heterophily is direction-dependent
on both datasets (Elliptic 0.66 vs 0.52, p < 0.001). The model was tested with a controlled 2×2 ablation, 5 seeds and a
bootstrap that includes training variance, under a decision rule fixed in advance. The result is negative but well
controlled, and it explains *when* graph structure helps: not on Elliptic, strongly on AMLworld (+0.13 PR-AUC). As the
proposal itself said, a null result bounds where direction helps. [§0a, §3]

**2. NADir has the highest PR-AUC on AMLworld. Why don't you claim it's the best?**
Because the difference isn't reliable. NADir's seed-averaged PR-AUC is 0.217, but its margin over Dir-Global is +0.012
with a two-level 95% CI of [−0.033, +0.065], and over GraphSAGE +0.030 [−0.003, +0.060]. The spread across seeds
(0.01–0.06) is as large as the gaps between models. Claiming superiority would be overclaiming. [§2.4 Table B]

**3. Earlier you had evidence that direction helps significantly. What happened?**
With 3 seeds and a bootstrap over test accounts only, two direction contrasts looked significant. That bootstrap ignores
training variance. With 5 seeds and a two-level bootstrap (seeds and accounts), none is significant, so I withdrew the
claim and logged the correction. I'd rather report the stricter result. [REPRO_LOG 2026-11-26 07:10]

**4. If direction-dependent heterophily exists, why doesn't using direction help?**
Three measured reasons. On Elliptic, the node features are strong (the MLP matches every graph model), only 15.6% of
edges have both ends labelled, and illicit homophily drops in the test period (0.70 → 0.48). On AMLworld the asymmetry is
real but small (h_in ≤ 0.14), so the neighbour-label signal direction could exploit is weak. What distinguishes illicit
accounts there is structure (out-degree 13–42 vs ≈ 1), which undirected models also see. Testing this explanation directly
is the planned synthetic study. [§2.1–2.3]

**5. Why does the graph help so much on AMLworld but not on Elliptic?**
AMLworld laundering is generated as transaction patterns (fan-out, cycles, scatter-gather), so the signal lives in the
graph: GraphSAGE − MLP is +0.132 [+0.099, +0.157], 5/5 seeds. On Elliptic, the features already include one-hop aggregates
and the labelled neighbourhood is sparse and drifts, so graph models add nothing. [§2.3, §2.4]

## B. Methodology

**6. How do you know the AMLworld homophily result isn't an artefact of how you made the labels?**
It partly would be: under the "any" rule, both ends of every laundering payment are illicit by construction. That is why
I report homophily excluding laundering edges, and the in > out asymmetry holds there in all 6 rule × window cases
(p < 0.005 each). With all edges included the effect is inconsistent, and I say so. [§1.3, §2.2]

**7. Is there leakage between train and test?**
Splits are chronological and inductive: Elliptic has no edges across time steps; AMLworld windows (1–6, 7–8, 9–10 Sep) are
separate graphs. Standardisation uses training-period statistics only. On AMLworld I dropped 11–18 Sep, because 655 of
its 1,108 transactions are laundering, which would make "active after 10 Sep" a giveaway. The laundering flag is never a
feature. [§1.3]

**8. Did you tune the models? Maybe NADir just needed different hyperparameters.**
No: all neural models share one set of defaults, so the comparison is equal but untuned. That is a stated limitation.
NADir hit the 200-epoch cap in 2 of 5 seeds, so it may be slightly under-trained. A pre-registered tuning sweep is the
first item of future work. It could move point estimates; with gaps this small it is unlikely to create a robust ranking.
[§4]

**9. Why PR-AUC rather than accuracy or F1?**
Positives are 0.2–2% of nodes; accuracy would be ≈ 99% for a model that flags nothing. PR-AUC is threshold-free and
focuses on the rare class. F1 needs a threshold, which I tune on validation and also report at 0.5. [§1.5]

**10. Why only 5 seeds?**
Compute on a 4 GB laptop GPU: one NADir run takes ≈ 5 minutes on AMLworld. Five seeds resolve differences of about
0.03 PR-AUC; smaller gaps can't be resolved, and I say so rather than over-interpret them. [§4]

**11. What exactly is the two-level bootstrap?**
For each of 500 resamples I draw seeds with replacement (shared between the two models compared), average their
predictions, then reweight test accounts with Poisson(1) weights, and recompute the PR-AUC difference. The interval
therefore reflects both which training runs you happened to get and which test accounts you happened to sample. [§1.5]

**12. What did you pre-register?**
Before the 5-seed results existed, I wrote in the log: the node gate counts as beneficial only if the two-level 95% CI
for NADir − Dir-Global excludes 0 under "any" and is not significantly negative under "sender". It didn't meet the first
condition. [REPRO_LOG 2026-11-25 23:00]

## C. The model

**13. Your proposal had independent sigmoid gates; the implementation uses a softmax. Why, and does it matter?**
The implemented gates are a softmax over self / in / out, so they sum to one. That is a deviation from the proposal,
which I declare. It removes the "both high" and "both low" cases. It may matter, so independent gates are the next model
variant to test. It doesn't affect RQ1, and the 2×2 comparisons are internally fair because all four variants use the same
gating form. [§1.4, §4]

**14. How is NADir different from DirGNN and CAGNN?**
DirGNN aggregates in- and out-neighbours separately but mixes them with one weight for the whole graph. CAGNN learns a
per-node weight but over a single undirected neighbourhood. NADir learns per-node weights over self, in and out. The 2×2
design isolates each ingredient: Dir-Global ≈ DirGNN with a learned weight; CAGNN-style = undirected per-node gate. [§1.4]

**15. What do the gates actually learn?**
They differ by class in the direction the theory predicts. Under "any", illicit accounts weight in-neighbours 0.31 vs 0.18
for licit, matching h_in > h_out. Under "sender", illicit senders weight out-neighbours 0.40 vs 0.21, consistent with
fan-out. And an undirected per-node gate collapses to ignoring the graph under "sender" (self ≈ 0.97); separate in/out
channels avoid that. [§2.4]

**16. NADir leads on every laundering pattern. Isn't that a positive result?**
It's descriptive: NADir has the highest recall at a fixed budget on all eight patterns (e.g. fan-out 0.85 vs 0.71 for
Dir-Global). I didn't compute confidence intervals per pattern, and the overall PR-AUC margin isn't significant, so I
present it as consistent with NADir being useful, not as proof. [§2.4 Table C]

## D. Data and scope

**17. AMLworld is synthetic. How much do the results transfer to real banks?**
Limited: simulated typologies are probably more regular than real laundering. That is why Elliptic (real) is paired with
it, and why the RQ1 result matters most: the same sign on both. Real bank data is future work, subject to access. [§4]

**18. Why classify accounts instead of transactions, as Multi-GNN does?**
The thesis is about node-level (account-level) weighting of neighbourhoods, so account classification keeps the question
intact, and it runs on modest hardware. The cost: results are not comparable to transaction-level numbers such as
Multi-GNN's (Egressy et al., 2024), and I don't compare them. [§3 N4]

**19. Why two label rules for AMLworld?**
Labels sit on transactions; the account label must be derived. "Any" (sent or received laundering) is the natural
account-level reading; "sender" checks how much conclusions depend on that choice. Main conclusions are stated under
"any". Under "sender", direction and the node gate again give no reliable gain, but two things differ: the graph-vs-MLP
gain is not significant (the MLP is very unstable across seeds there), and the undirected per-node gate collapses. So the
graph effect depends on the label rule, and I report both. [§1.2, §2.4]

**20. What's the 'dark market shutdown' result on Elliptic?**
After step 43, every model's F1 drops to ≈ 0 (≤ 0.02), as Weber et al. also found. Laundering behaviour changed and no
model trained on earlier steps generalises. It is a property of the dataset, not of my models. [§2.3]

## E. Contribution and future work

**21a. Isn't per-node weighting of in- and out-neighbours already published? (NDDGNN, IJCAI 2024; DHGNN)**
Yes, and I don't claim the mechanism as new. NDDGNN (Huang et al., IJCAI 2024) fuses in- and out-neighbour aggregations with
per-node weights, and DHGNN (Zhang et al., Information Fusion) uses per-node gating with separate forward and backward
encoders. Both were evaluated on general benchmarks (citation and Wikipedia graphs), not financial data. My contribution is
the AML-specific evidence: the direction-aware homophily analysis with controls for label-induced homophily, and a
controlled, variance-aware test of whether such mechanisms help on AML graphs. They don't reliably, which bounds the claims
those papers might suggest for this domain. NADir is the instrument for that test. [LIT_REVIEW_PLAN §2.3]

**21. In one sentence, what's your contribution?**
Evidence on two datasets that heterophily in AML graphs is direction-dependent, plus a controlled, variance-aware test
showing that exploiting it with directional or node-adaptive aggregation does not reliably beat strong undirected
baselines, and an interpretable directional gate.

**22. What would you do with six more months?**
A synthetic regime study: generate directed graphs where I control the in/out homophily gap, feature strength and how much
direction varies between nodes, and map where direction and the node gate win, then place Elliptic and AMLworld on that
map. Plus a pre-registered tuning sweep, independent sigmoid gates, edge features, and LI-Small. [§3 O1–O3]

**23. Is the work reproducible?**
Yes. Code, pinned requirements, every run's results (`runs.csv`), and a timestamped log of every step and decision —
including the correction in S03 — are in the repository (`docs/REPRO_LOG.md`, `docs/SESSIONS.md`), with commits tagged by
session.

---

## Phrases to have ready

- "That's a fair challenge; the honest answer is…"
- "The difference is within training variance, so I don't claim it."
- "That was a deliberate design choice, because…"
- "That's a limitation I state in the thesis; the next step would be…"
