"""RQ2 figure: controlled PR-AUC contrasts from the 2x2 ablation, with 95% intervals.

AMLworld: point = difference of seed-averaged test PR-AUC; interval = two-level paired
bootstrap (seeds + test accounts) from results_aml/analysis.json (aml_analysis.py).
Elliptic (LF, results_gpu5/runs.csv): only per-seed scores were saved, so the interval is a
paired t-interval over the 5 seeds (df = 4); this is seed-level only and stated on the figure.
Writes results_gpu5/contrasts_elliptic.json and results_aml/fig_rq2_contrasts.{png,pdf}."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, NS = "#191919", "#666666", "#e6e6e6", "#9a9a9a"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})

# (label, AMLworld contrast key, Elliptic model A, Elliptic model B)
ROWS = [
    ("Graph vs no graph\nGraphSAGE − MLP", "SAGE − MLP (graph vs no graph)", "SAGE", "MLP"),
    ("Direction, global gate\nDir-Global − Undir-Global", "Dir-Global − Undir-Global (direction, global gate)", "Dir-Global", "Undir-Global"),
    ("Direction, per-node gate\nNADir − CAGNN-style", "NADir − CAGNN-style (direction, node gate)", "NADir (Dir-Node, proposed)", "CAGNN-style (Undir-Node)"),
    ("Per-node gate, directed\nNADir − Dir-Global", "NADir − Dir-Global (node gate, directed)", "NADir (Dir-Node, proposed)", "Dir-Global"),
    ("Per-node gate, undirected\nCAGNN-style − Undir-Global", "CAGNN-style − Undir-Global (node gate, undirected)", "CAGNN-style (Undir-Node)", "Undir-Global"),
    ("Proposed vs strong baseline\nNADir − GraphSAGE", "NADir − SAGE (proposed vs SAGE)", "NADir (Dir-Node, proposed)", "SAGE"),
]

A = json.load(open("results_aml/analysis.json", encoding="utf-8"))
r = pd.read_csv("results_gpu5/runs.csv")
r = r[r.features == "LF"].pivot_table(index="seed", columns="model", values="test_pr_auc")
T4 = 2.776  # t(0.975, df=4)
ell = {}
for lab, _, a, b in ROWS:
    d = (r[a] - r[b]).values
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    ell[lab.split("\n")[1]] = {"diff": float(m), "ci_lo": float(m - T4 * se), "ci_hi": float(m + T4 * se),
                               "n_pos": int((d > 0).sum()), "n": int(len(d))}
json.dump(ell, open("results_gpu5/contrasts_elliptic.json", "w", encoding="utf-8"), indent=2)

panels = []
for rule, title in (("any", "AMLworld · sent or received"), ("sender", "AMLworld · sent only")):
    C = A[rule]["contrasts"]
    panels.append((title, "two-level bootstrap (seeds + accounts)",
                   [(C[k]["diff"], C[k]["two_level"]["ci_lo"], C[k]["two_level"]["ci_hi"]) for _, k, _, _ in ROWS]))
panels.append(("Elliptic · local features", "seed-level t-interval (5 seeds)",
               [(ell[l.split("\n")[1]]["diff"], ell[l.split("\n")[1]]["ci_lo"], ell[l.split("\n")[1]]["ci_hi"]) for l, *_ in ROWS]))

fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.9), sharey=True)
ys = np.arange(len(ROWS))[::-1]
for ax, (title, sub, vals) in zip(axes, panels):
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    for y, (m, lo, hi) in zip(ys, vals):
        c = BLUE if lo > 0 else ORANGE if hi < 0 else NS
        ax.plot([lo, hi], [y, y], color=c, lw=2.2, solid_capstyle="round", zorder=2)
        ax.plot(m, y, "o", ms=6.5, color=c, zorder=3)
        ax.text(m, y + 0.22, f"{m:+.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axhspan(ys[0] - 0.5, ys[0] + 0.5, color="#f2f4f8", zorder=0)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_title(f"{title}\n", fontsize=9.5, color=INK, loc="left")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=INK2)
    ax.set_xlabel("Δ test PR-AUC", fontsize=8.5)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(ys, [l for l, *_ in ROWS], fontsize=8.5)
axes[0].set_ylim(-0.6, len(ROWS) - 0.3)
fig.text(0.01, -0.03, "Dot = difference, line = 95% interval. Blue: interval above 0 (significant gain); orange: below 0 (significant loss); grey: includes 0 (no reliable difference).",
         fontsize=8, color=INK2)
fig.tight_layout(w_pad=1.2)
for ext in ("png", "pdf"):
    fig.savefig(f"results_aml/fig_rq2_contrasts.{ext}", dpi=200, bbox_inches="tight")
print(json.dumps(ell, indent=1))
