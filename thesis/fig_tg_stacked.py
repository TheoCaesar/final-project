import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, INK2 = "#191919", "#666666"
ILL, LIC = "#c0392b", "#257de0"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})

fig = plt.figure(figsize=(7.2, 9.6))
# ---- panel (a): raw transaction rows
ax = fig.add_axes([0.0, 0.60, 1.0, 0.40]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(0.02, 0.95, "(a) Raw payment records (excerpt)", fontsize=10, color=INK, weight="bold")
hdr = ["Time", "From account", "To account", "Amount", "Format", "Laund."]
rows = [
    ["09-01 00:04", "…597B0", "…599A0 (v)", "34,254 SAR", "ACH", "1"],
    ["09-01 06:27", "…599F0", "…599A0 (v)", "48,937 SAR", "Wire", "0"],
    ["09-01 16:40", "…8EE20", "…599A0 (v)", "1,024 SAR", "Cheque", "0"],
    ["09-01 19:27", "…22980", "…599A0 (v)", "5,972 SAR", "ACH", "1"],
    ["09-04 05:06", "…83280", "…599A0 (v)", "50,446 SAR", "ACH", "1"],
    ["09-04 14:59", "…599A0 (v)", "…597B0", "64,379 SAR", "ACH", "1"],
    ["09-0x", "…599A0 (v)", "…CFE0", "various", "5 formats", "0"],
]
xs = [0.0, 0.17, 0.36, 0.58, 0.77, 0.91]
y0 = 0.86
for x, h in zip(xs, hdr):
    ax.text(x, y0, h, fontsize=9, weight="bold", color=INK)
ax.plot([0.02, 0.97], [y0 - 0.025] * 2, color=INK2, lw=0.8)
for i, r in enumerate(rows):
    y = y0 - 0.075 * (i + 1)
    for x, c in zip(xs, r):
        col = ILL if (r[-1] == "1" and c == r[-1]) else INK
        ax.text(x, y, c, fontsize=9, color=col)
ax.text(0.02, 0.24, "Each row is one payment: a directed edge payer → payee.\n"
        "Repeated payments between the same pair are merged into one edge;\n"
        "self-transfers are kept as a node feature, not an edge.\n"
        "An account is labelled illicit if it sent or received at least one\n"
        "laundering payment in the window (rule ‘any’).", fontsize=9, color=INK2, va="top")
ax.annotate("", xy=(0.5, -0.04), xytext=(0.5, 0.06), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.5))

# ---- panel (b): ego graph of the account
bx = fig.add_axes([0.0, 0.0, 1.0, 0.58]); bx.axis("off"); bx.set_xlim(-1.25, 1.35); bx.set_ylim(-1.1, 1.1)
bx.text(-1.22, 1.03, "(b) The same records as a directed graph around account v", fontsize=10, color=INK, weight="bold")
nodes = {
    "v": (0, 0, "ill"),
    "…597B0": (-0.95, 0.62, "ill"), "…22980": (-0.95, 0.1, "ill"), "…83280": (-0.95, -0.42, "ill"),
    "…8EE20": (-0.45, 0.85, "lic"), "…BCB10": (-0.45, -0.8, "lic"), "…599F0": (-1.05, -0.88, "lic"),
    "…CFE0": (0.95, -0.55, "lic"),
}
def pos(n): return nodes[n][0], nodes[n][1]
def arrow(a, b, laund, rad=0.0, lw=1.4):
    p = FancyArrowPatch(pos(a), pos(b), arrowstyle="-|>", mutation_scale=12, lw=lw,
                        color=(ILL if laund else "#9a9a9a"), connectionstyle=f"arc3,rad={rad}",
                        shrinkA=13, shrinkB=13, zorder=1, linestyle="-" if laund else "--")
    bx.add_patch(p)
# incoming
for n in ["…597B0", "…22980", "…83280"]:
    arrow(n, "v", True, rad=0.15)
for n in ["…8EE20", "…BCB10", "…599F0"]:
    arrow(n, "v", False)
# outgoing: back to the same three (reciprocal), plus a licit payee
for n in ["…597B0", "…22980", "…83280"]:
    arrow("v", n, True, rad=0.15)
arrow("v", "…CFE0", False)
for n, (x, y, c) in nodes.items():
    big = n == "v"
    bx.scatter([x], [y], s=900 if big else 420, color=(ILL if c == "ill" else LIC), zorder=3, edgecolor="white", lw=1.5)
    bx.text(x, y - (0.2 if not big else 0.0), n if not big else "v", ha="center", va="center" if big else "top",
            fontsize=8.5 if not big else 11, color="white" if big else INK, weight="bold" if big else None, zorder=4)
bx.text(0.0, -0.22, "…599A0", ha="center", va="top", fontsize=8.5, color=INK)
# legend
lx, ly = 0.45, 0.95
bx.scatter([lx], [ly], s=120, color=ILL); bx.text(lx + 0.07, ly, "illicit account", va="center", fontsize=8)
bx.scatter([lx], [ly - 0.13], s=120, color=LIC); bx.text(lx + 0.07, ly - 0.13, "licit account", va="center", fontsize=8)
bx.plot([lx - 0.05, lx + 0.03], [ly - 0.26] * 2, color=ILL, lw=1.6); bx.text(lx + 0.07, ly - 0.26, "laundering payment", va="center", fontsize=8)
bx.plot([lx - 0.05, lx + 0.03], [ly - 0.39] * 2, color="#9a9a9a", lw=1.4, ls="--"); bx.text(lx + 0.07, ly - 0.39, "ordinary payment", va="center", fontsize=8)
bx.text(0.45, 0.25, "In-neighbours of v: 6 payers\nOut-neighbours of v: 4 payees\n3 counterparties pay v and are paid\nby v (reciprocal edges)",
        fontsize=8, color=INK2, va="top")
fig.savefig("fig_transaction_graph_stacked.png", dpi=220, bbox_inches="tight")
print("ok")
