"""Stage 2 on AMLworld: is heterophily direction-dependent for illicit accounts?

Caveat handled here: under the "any" rule both ends of every laundering payment are illicit
by construction, so homophily is partly mechanical. We therefore report each statistic
  (a) on all edges, and
  (b) excluding edges that carry a laundering payment ("non-laundering edges"),
under both labelling rules ("any", "sender"). (b) asks whether illicit accounts are linked
to other illicit accounts through their ordinary payments as well.
Outputs results_aml/homophily.{json,md}
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from amlworld import load_amlworld
from homophily import node_dir_homophily, flip_test, adjusted_homophily, compat


def stats(src, dst, y, n, perms):
    _, C = compat(y[src], y[dst])
    h_in, c_in, h_out, c_out = node_dir_homophily(src, dst, y, n)
    m = y == 1
    deg_in = np.bincount(dst, minlength=n); deg_out = np.bincount(src, minlength=n)
    return {
        "n_edges": int(len(src)),
        "edge_homophily": float((y[src] == y[dst]).mean()),
        "adjusted_homophily": adjusted_homophily(y[src], y[dst]),
        "P(dst illicit | src illicit)": float(C[1, 1]),
        "P(src illicit | dst illicit)": float(compat(y[dst], y[src])[1][1, 1]),
        "illicit_h_in": float(np.nanmean(h_in[m])), "illicit_h_out": float(np.nanmean(h_out[m])),
        "illicit_cov_in": float((c_in[m] > 0).mean()), "illicit_cov_out": float((c_out[m] > 0).mean()),
        "licit_h_in": float(np.nanmean(h_in[~m])), "licit_h_out": float(np.nanmean(h_out[~m])),
        "illicit_mean_in_deg": float(deg_in[m].mean()), "illicit_mean_out_deg": float(deg_out[m].mean()),
        "licit_mean_in_deg": float(deg_in[~m].mean()), "licit_mean_out_deg": float(deg_out[~m].mean()),
        "flip_test_illicit": flip_test(src, dst, y, n, 1, perms),
    }


def run(raw, out, perms):
    R = {}
    for rule in ["any", "sender"]:
        S = load_amlworld(raw, rule, cache=f"data/processed/amlworld_{rule}.pt")
        for split, d in S.items():
            y = d.y.numpy(); n = d.num_nodes
            src, dst = d.edge_index.numpy(); lm = d.edge_laund.numpy()
            R[f"{rule}/{split}"] = {"n_nodes": n, "n_illicit": int(y.sum()),
                                    "all_edges": stats(src, dst, y, n, perms),
                                    "non_laundering_edges": stats(src[~lm], dst[~lm], y, n, perms)}
            print(rule, split, "done", flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump(R, open(os.path.join(out, "homophily.json"), "w", encoding="utf-8"), indent=2)
    open(os.path.join(out, "homophily.md"), "w", encoding="utf-8").write(to_md(R))
    return R


def to_md(R):
    L = ["# Direction-aware homophily, AMLworld HI-Small (account level)\n",
         "Windows: train 1–6 Sep, val 7–8 Sep, test 9–10 Sep 2022. Edges = unique directed payer→payee pairs.",
         "h_in / h_out = mean over illicit accounts of the share of in-/out-neighbours that are illicit (covered accounts only).",
         "Flip test: H0 = direction carries no class information (each edge reversed with p=0.5).\n"]
    for view in ["all_edges", "non_laundering_edges"]:
        L += [f"\n## {view.replace('_', ' ')}\n",
              "| rule/window | illicit | edges | h_edge | h_adj | illicit h_in | illicit h_out | cov in/out | out−in | null sd | p | licit h_in/h_out |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in R.items():
            s = r[view]; f = s["flip_test_illicit"]
            L.append(f"| {k} | {r['n_illicit']:,} | {s['n_edges']:,} | {s['edge_homophily']:.3f} | {s['adjusted_homophily']:.3f} | "
                     f"{s['illicit_h_in']:.3f} | {s['illicit_h_out']:.3f} | {s['illicit_cov_in']:.2f}/{s['illicit_cov_out']:.2f} | "
                     f"{f['observed_h_out_minus_h_in']:+.3f} | {f['null_std']:.3f} | {f['p_value_two_sided']:.3f} | "
                     f"{s['licit_h_in']:.3f}/{s['licit_h_out']:.3f} |")
    L += ["\n## Degree (all edges)\n", "| rule/window | illicit in-deg | illicit out-deg | licit in-deg | licit out-deg |", "|---|---|---|---|---|"]
    for k, r in R.items():
        s = r["all_edges"]
        L.append(f"| {k} | {s['illicit_mean_in_deg']:.2f} | {s['illicit_mean_out_deg']:.2f} | {s['licit_mean_in_deg']:.2f} | {s['licit_mean_out_deg']:.2f} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="data/amlworld")
    ap.add_argument("--out", default="results_aml"); ap.add_argument("--perms", type=int, default=200)
    a = ap.parse_args(); run(a.raw, a.out, a.perms); print(open(os.path.join(a.out, "homophily.md"), encoding="utf-8").read())
