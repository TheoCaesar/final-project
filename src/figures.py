"""Thesis figures (static PNG + PDF) from results/*.json|csv."""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"      # categorical slots 1, 2
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_homophily(out):
    R = json.load(open(os.path.join(out, "homophily.json"), encoding="utf-8"))
    groups = [("All steps", R["per_class"]), ("Steps 1–34", R["per_class_steps_1_34"]), ("Steps 35–49", R["per_class_steps_35_49"])]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    w = 0.36
    for i, (lab, pc) in enumerate(groups):
        hi, ho = pc["illicit"]["h_in (mean over covered nodes)"], pc["illicit"]["h_out (mean over covered nodes)"]
        for dx, v, c in [(-w / 2 - 0.01, hi, BLUE), (w / 2 + 0.01, ho, ORANGE)]:
            ax.bar(i + dx, v, w, color=c, zorder=2)
            ax.text(i + dx, v + 0.015, f"{v:.2f}", ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set_ylim(0, 0.85); ax.set_ylabel("Share of labelled neighbours\nthat are illicit")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.bar(0, 0, color=BLUE, label="Incoming (funding sources)"); ax.bar(0, 0, color=ORANGE, label="Outgoing (where funds go)")
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.set_title("Illicit transactions: neighbour homophily by edge direction (Elliptic)", fontsize=10, color=INK, loc="left")
    save(fig, out, "fig_direction_homophily")


def fig_models(out):
    r = pd.read_csv(os.path.join(out, "runs.csv"))
    order = list(dict.fromkeys(r["model"]))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 0.38 * len(order) + 1.0))
    for feat, c, off, lab in [("LF", BLUE, 0.13, "Local features (93)"), ("AF", ORANGE, -0.13, "All features (165)")]:
        g = r[r.features == feat].groupby("model")["test_pr_auc"].agg(["mean", "std"]).reindex(order)
        y = [i + off for i in range(len(order))]
        ax.errorbar(g["mean"], y, xerr=g["std"], fmt="o", ms=6, color=c, ecolor=c, elinewidth=1.5, capsize=0, label=lab, zorder=3)
    ax.set_yticks(range(len(order)), order)
    ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_xlabel("Test PR-AUC, illicit class (mean ± sd over seeds)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    ax.set_title("Model comparison, temporal test steps 35–49", fontsize=10, color=INK, loc="left", pad=24)
    save(fig, out, "fig_model_prauc")


GREEN, PURPLE = "#2a9d6f", "#8e5bd0"   # categorical slots 3, 4


def fig_aml(res):
    """AMLworld: per-seed PR-AUC by model and rule; recall by laundering pattern (rule any)."""
    r = pd.read_csv(os.path.join(res, "runs.csv"))
    order = list(dict.fromkeys(r["model"]))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 0.38 * len(order) + 1.0))
    for rule, c, off, lab in [("any", BLUE, 0.13, "Label: sent or received laundering"), ("sender", ORANGE, -0.13, "Label: sent laundering")]:
        g = r[r.rule == rule].groupby("model")["test_pr_auc"].agg(["mean", "std"]).reindex(order)
        ax.errorbar(g["mean"], [i + off for i in range(len(order))], xerr=g["std"], fmt="o", ms=6, color=c,
                    ecolor=c, elinewidth=1.5, capsize=0, label=lab, zorder=3)
    ax.set_yticks(range(len(order)), order); ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlabel(f"Test PR-AUC, illicit accounts (mean ± sd over {r.seed.nunique()} seeds)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, fontsize=9)
    ax.set_title("AMLworld HI-Small: model comparison (test 9–10 Sep)", fontsize=10, color=INK, loc="left", pad=40)
    save(fig, res, "fig_aml_prauc")

    A = json.load(open(os.path.join(res, "analysis.json"), encoding="utf-8"))["any"]
    pr, cnt = A["pattern_recall_topk"], A["pattern_counts"]
    pats = sorted(cnt, key=lambda z: -pr["NADir"].get(z, 0))[::-1]
    show = [("MLP", "MLP (no graph)", INK2), ("SAGE", "SAGE (undirected)", BLUE), ("Dir-Global", "Dir-Global", GREEN),
            ("NADir", "NADir (proposed)", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    h = 0.19
    for j, (m, lab, c) in enumerate(show):
        ys = [i + (1.5 - j) * (h + 0.01) for i in range(len(pats))]
        ax.barh(ys, [pr[m].get(p, 0) for p in pats], h, color=c, label=lab, zorder=2)
    ax.set_yticks(range(len(pats)), [f"{p.title()} (n={cnt[p]})" for p in pats])
    ax.set_xlim(0, 1); ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlabel(f"Recall of involved illicit accounts at a top-{A['k']} budget (seed-averaged scores)")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    ax.set_title("AMLworld: detection by laundering pattern (label: sent or received)", fontsize=10, color=INK, loc="left", pad=40)
    save(fig, res, "fig_aml_patterns")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results")
    ap.add_argument("--aml", action="store_true", help="AMLworld results folder"); a = ap.parse_args()
    if a.aml:
        fig_aml(a.out)
    else:
        fig_homophily(a.out)
        if os.path.exists(os.path.join(a.out, "runs.csv")):
            fig_models(a.out)
