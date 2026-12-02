import pandas as pd, numpy as np, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ILL, LIC, UNK = "#c0392b", "#257de0", "#c9c9c9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
U = "/mnt/user-data/uploads/final-project/"

# ---------------- Figure: Elliptic class composition per time step
t = pd.read_csv(U + "results/elliptic_class_by_step.csv").set_index("t")
fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
x = t.index.values
ax.bar(x, t["1"], color=ILL, width=0.8, label="Illicit", zorder=2)
ax.bar(x, t["2"], bottom=t["1"], color=LIC, width=0.8, label="Licit", zorder=2)
ax.bar(x, t["unknown"], bottom=t["1"] + t["2"], color=UNK, width=0.8, label="Unknown", zorder=2)
for a in (ax, bx):
    a.axvline(34.5, color=INK, lw=1, ls="--"); a.yaxis.grid(True, color=GRID, zorder=0)
ax.text(34.8, 7600, "test period", fontsize=8, color=INK)
ax.set_ylabel("Transactions"); ax.set_xlim(0.3, 49.7)
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8)
bx.bar(x, t["1"], color=ILL, width=0.8, zorder=2)
bx.annotate("dark-market shutdown (step 43)", xy=(43, 30), xytext=(36, 290), fontsize=8, color=INK, arrowprops=dict(arrowstyle="->", color=INK2))
bx.set_ylabel("Illicit"); bx.set_xlabel("Time step (about two weeks apart)")
fig.align_ylabels(); fig.tight_layout()
fig.savefig("fig_elliptic_steps.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure: AMLworld payments and laundering share per day
d = pd.read_csv(U + "results_aml/transactions_by_day.csv")
d["dd"] = d["day"].str[-2:].astype(int); d["share"] = 100 * d["laund"] / d["n"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 4.2), sharex=True)
for a in (a1, a2):
    for lo, hi, lab, c in ((0.5, 6.5, "train", "#e8f0fb"), (6.5, 8.5, "val", "#f3f3f3"), (8.5, 10.5, "test", "#fdeee4"), (10.5, 18.5, "excluded", "#ffffff")):
        a.axvspan(lo, hi, color=c, zorder=0)
    a.yaxis.grid(True, color=GRID, zorder=0)
a1.bar(d.dd, d.n, color=LIC, width=0.7, zorder=2); a1.set_yscale("log"); a1.set_ylabel("Payments per day")
for lo, hi, lab in ((0.5, 6.5, "training"), (6.5, 8.5, "validation"), (8.5, 10.5, "test"), (10.5, 18.5, "excluded (end-of-data artefact)")):
    a1.text((lo + hi) / 2, 3e6, lab, ha="center", fontsize=8, color=INK)
a1.set_ylim(5, 1e7)
a2.bar(d.dd, d.share, color=ILL, width=0.7, zorder=2); a2.set_yscale("log"); a2.set_ylabel("Laundering share (%)")
for xx, v in zip(d.dd, d.share):
    a2.text(xx, v * 1.25, f"{v:.2g}", ha="center", fontsize=6.5, color=INK)
a2.set_ylim(0.01, 300)
a2.set_xticks(range(1, 19)); a2.set_xlabel("Day of September 2022")
fig.align_ylabels(); fig.tight_layout()
fig.savefig("fig_aml_days.png", dpi=220, bbox_inches="tight"); plt.close(fig)

# ---------------- Figure: the eight typologies (one real instance each)
p = pd.read_csv(U + "data/processed/patterns_parsed.csv")
p = p[p.src != p.dst]
target = {"FAN-OUT": 7, "FAN-IN": 7, "GATHER-SCATTER": 8, "SCATTER-GATHER": 8, "CYCLE": 6, "RANDOM": 5, "BIPARTITE": 6, "STACK": 9}
order = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "RANDOM", "BIPARTITE", "STACK"]
names = {"FAN-OUT": "Fan-out", "FAN-IN": "Fan-in", "GATHER-SCATTER": "Gather–scatter", "SCATTER-GATHER": "Scatter–gather",
         "CYCLE": "Cycle", "RANDOM": "Random", "BIPARTITE": "Bipartite", "STACK": "Stack"}
fig, axes = plt.subplots(2, 4, figsize=(9.4, 4.6))
for ax, typ in zip(axes.flat, order):
    q = p[p.type == typ]
    sizes = q.drop_duplicates(["attempt", "src", "dst"]).groupby("attempt").size()
    att = (sizes - target[typ]).abs().sort_values(kind="stable").index[0]
    e = q[q.attempt == att].drop_duplicates(["src", "dst"])
    G = nx.DiGraph(); G.add_edges_from(zip(e.src, e.dst))
    if typ == "CYCLE":
        pos = nx.circular_layout(G)
    else:
        try:
            for v in nx.topological_sort(G):
                G.nodes[v]["layer"] = max([G.nodes[u]["layer"] + 1 for u in G.predecessors(v)], default=0)
            pos = nx.multipartite_layout(G, subset_key="layer")
        except nx.NetworkXUnfeasible:
            pos = nx.kamada_kawai_layout(G)
        if typ == "RANDOM":
            pos = {v: (xy[0], 0.35 * np.sin(3 * xy[0])) for v, xy in pos.items()}
    xs = np.array(list(pos.values()))
    for u, v in G.edges():
        ax.add_patch(FancyArrowPatch(pos[u], pos[v], arrowstyle="-|>", mutation_scale=9, lw=1.0, color=INK2,
                                     shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=0.08"))
    ax.scatter(xs[:, 0], xs[:, 1], s=60, color=ILL, edgecolor="white", lw=1, zorder=3)
    pad = 0.25
    ax.set_xlim(xs[:, 0].min() - pad, xs[:, 0].max() + pad); ax.set_ylim(xs[:, 1].min() - pad, xs[:, 1].max() + pad)
    ax.set_title(f"{names[typ]}\n{G.number_of_nodes()} accounts, {G.number_of_edges()} payments", fontsize=8.5, color=INK)
    ax.axis("off")
fig.tight_layout()
fig.savefig("fig_aml_typologies.png", dpi=220, bbox_inches="tight"); plt.close(fig)
print("ok")
