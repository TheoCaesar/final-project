"""RQ1 figure for AMLworld: incoming vs outgoing illicit homophily of illicit accounts,
non-laundering edges only (removes the label-defining edges), per label rule and window.
Reads results_aml/homophily.json; writes results_aml/fig_aml_direction.{png,pdf}."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

out = sys.argv[1] if len(sys.argv) > 1 else "results_aml"
d = json.load(open(os.path.join(out, "homophily.json"), encoding="utf-8"))
keys = ["any/train", "any/val", "any/test", "sender/train", "sender/val", "sender/test"]
lab = {"train": "Train\n1–6 Sep", "val": "Val\n7–8 Sep", "test": "Test\n9–10 Sep"}
EK = [k for k in d[keys[0]] if k.startswith("non")][0]

fig, ax = plt.subplots(figsize=(6.2, 3.4))
w = 0.36
xs = [0, 1, 2, 3.6, 4.6, 5.6]
for x, k in zip(xs, keys):
    e = d[k][EK]
    for dx, v, c in ((-w / 2, e["illicit_h_in"], BLUE), (w / 2, e["illicit_h_out"], ORANGE)):
        ax.bar(x + dx, v, w, color=c, zorder=2)
        ax.text(x + dx, v + 0.004, f"{v:.2f}", ha="center", va="bottom", color=INK, fontsize=8.5)
ax.set_xticks(xs, [lab[k.split("/")[1]] for k in keys], fontsize=8.5)
for x0, t in ((1, "Label: sent or received laundering"), (4.6, "Label: sent laundering")):
    ax.text(x0, 0.185, t, ha="center", color=INK, fontsize=9)
ax.set_ylim(0, 0.2); ax.set_ylabel("Share of neighbours\nthat are illicit")
ax.yaxis.grid(True, color=GRID, zorder=0)
ax.bar(0, 0, color=BLUE, label="Incoming (who pays them)"); ax.bar(0, 0, color=ORANGE, label="Outgoing (whom they pay)")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9), fontsize=8.5)
ax.set_title("Illicit accounts: homophily by direction (AMLworld, non-laundering edges)", fontsize=10, color=INK, loc="left")
fig.text(0.01, -0.04, "Edge-flip permutation test: incoming > outgoing in all six cases, p < 0.005.", fontsize=8.5, color=INK2)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(out, f"fig_aml_direction.{ext}"), dpi=200, bbox_inches="tight")
print("ok")
