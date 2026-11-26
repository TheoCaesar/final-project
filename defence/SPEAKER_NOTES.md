# Speaker notes — new defence deck (16 slides)

Target: 10–15 minutes, about 50 seconds per slide. Slide titles as on screen.

## 1. Direction-dependent heterophily in money-laundering transaction graphs

Introduce yourself and the question in one sentence: money moves in a direction, most graph models ignore that, and this work tests whether respecting it helps catch laundering. Set expectations: the answer is partly yes and partly no, and the thesis explains why.

## 2. Graph detectors average neighbours, but money moves in one direction

Three ideas: heterophily is the known problem in fraud graphs; direction is the overlooked part; and the existing fixes have not been tested where it matters. Be precise about novelty: per-node weighting of in- and out-neighbours has been proposed for general benchmark graphs (NDDGNN, IJCAI 2024; DHGNN, Information Fusion). This thesis does not claim the mechanism is new; it tests whether it helps on money-laundering graphs, and first whether the premise holds there.

## 3. Three questions, from structure to model

These are the proposal’s questions in the form they were tested. RQ1 is the premise; RQ2 and RQ3 separate the two ingredients of the proposed model, so that if something helps we know which part. The role analysis from the proposal is reported under RQ3, via the learned gate weights.

## 4. Two datasets: one real, one synthetic

Elliptic is real but mostly unlabelled; AMLworld is simulated but every laundering pattern is known. AMLworld labels sit on transactions, so account labels had to be derived — two rules, both reported. Mention the tail artifact: keeping it would let “active after 10 September” predict the label.

## 5. One layer, four variants: a controlled 2×2 ablation

Key point for the panel: because all four variants share one implementation, any difference is attributable to direction or to the gate, not to engineering. Be upfront about the softmax gates: the proposal planned independent sigmoids; the implementation constrained them to sum to one. This is listed as a limitation and as future work.

## 6. How the results were tested

Stress the two-level bootstrap: an earlier, test-set-only analysis with 3 seeds suggested direction helped significantly. With 5 seeds and training variance included, that did not hold, and the claim was withdrawn. The decision rule for the node gate was written into the log before the 5-seed results existed.

## 7. Illicit inflows are more illicit than outflows

This is the premise, and it holds. Read the chart left to right: the gap between incoming (blue) and outgoing (orange) persists in the training and test periods, although illicit homophily falls overall in the test period. Interpretation: layering — money comes from illicit sources and exits into the licit system. Caveat if asked: only 15.6% of edges have both ends labelled.

## 8. Same direction on synthetic bank data, but much weaker

The highlighted row is the honest test: once the payments that define the labels are removed, the asymmetry still has the same sign as on Elliptic, in every window and under both label rules. But it is small — the structure, not neighbour labels, is what distinguishes illicit accounts here.

## 9. On Elliptic, no graph model beats the features

A clean negative result, consistent with Weber et al., where a random forest beat GCN. The explanation connects back to RQ1: the asymmetry exists, but the neighbourhood signal is sparse and drifts over time, while the features already contain neighbourhood aggregates.

## 10. On AMLworld, graph models triple PR-AUC

Contrast with Elliptic: here laundering is defined by transaction patterns, so structure carries the signal and every graph model beats the feature-only baselines by a wide margin. NADir comes out on top, but look at the error bars: the graph models overlap. The next slide tests that properly.

## 11. Only the graph effect survives training variance

This is the slide the panel will probe. Every directional and node-gate contrast is positive or near zero, but none clears the two-level interval, which includes training variance. Say plainly that an earlier, weaker analysis looked significant and was withdrawn. The sender-rule exception is explained on the next slide.

## 12. NADir leads on every pattern; its gates follow roles

Two positives for the proposed model, both stated as descriptive: it ranks first on all eight AMLworld typologies, and its gate weights differ by class in the direction the theory predicts — more weight on incoming neighbours where RQ1 found them more informative, and on outgoing neighbours for senders. This answers the proposal’s role-analysis question.

## 13. What the evidence says

Deliver these as four sentences. The headline is the contrast: the structural premise holds, but exploiting it does not reliably beat strong undirected baselines on these datasets — and the thesis explains when graph structure matters at all.

## 14. What this thesis adds, and where it stops

Frame the contribution as an explained finding, not a new state of the art, in line with the research brief. Volunteer the limitations before the panel raises them; each has a concrete next step on the following slide.

## 15. Next: find the conditions under which direction pays off

The regime study is the natural continuation: a per-node gate should only pay off when nodes differ in which direction is informative, and synthetic graphs can test that directly. If asked why it was not done: the real-data results came first, and the study is designed to explain them.

## 16. The direction of money carries signal. Using it reliably is the open problem.

End on the one-sentence takeaway, then invite questions. Have the Q&A sheet ready.
