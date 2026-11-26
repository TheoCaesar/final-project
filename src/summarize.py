"""Aggregate results/runs.csv and gates.csv into results/summary.md (mean ± sd over seeds)."""
import argparse, os, sys
import pandas as pd

COLS = ["test_pr_auc", "test_roc_auc", "test_f1@val", "test_precision@val", "test_recall@val",
        "test_f1@0.5", "test_f1@val_pre43", "test_f1@val_post43"]


def fmt(g, c):
    return f"{g[c].mean():.3f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.3f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    r = pd.read_csv(os.path.join(a.out, "runs.csv"))
    order = list(dict.fromkeys(r["model"]))
    aml = "rule" in r.columns
    key = "rule" if aml else "features"
    cols = [c for c in COLS if c in r.columns]
    if aml:
        L = ["# Results — AMLworld HI-Small, account classification (train 1–6 Sep, val 7–8, test 9–10)\n",
             "Mean ± sd over seeds. Illicit = positive class. `@val` = threshold chosen on validation F1. "
             "Rule `any` = sent or received laundering; `sender` = sent laundering.\n"]
    else:
        L = ["# Results — Elliptic, temporal split (train 1–29, val 30–34, test 35–49)\n",
             "Mean ± sd over seeds. Illicit = positive class. `@val` = threshold chosen on validation F1. "
             "pre43/post43 = test steps before/after the dark-market shutdown.\n"]
    for feat in r[key].unique():
        sub = r[r[key] == feat]
        title = f"Label rule: {feat}" if aml else f"Features: {feat} ({'all 165' if feat == 'AF' else 'local 93 only'})"
        L += [f"\n## {title}\n", "| model | n | " + " | ".join(cols) + " | secs |", "|---" * (len(cols) + 3) + "|"]
        for m in order:
            g = sub[sub.model == m]
            if len(g):
                L.append(f"| {m} | {len(g)} | " + " | ".join(fmt(g, c) for c in cols) + f" | {g.secs.mean():.0f} |")
    gp = os.path.join(a.out, "gates.csv")
    if os.path.exists(gp):
        gt = pd.read_csv(gp)
        agg = gt.groupby([key, "model", "layer", "class"])[["gate_self", "gate_in", "gate_out", "gate_nbr"]].mean().round(3)
        L += ["\n## Mean gate weights on test nodes (averaged over seeds)\n", agg.reset_index().to_markdown(index=False)]
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    main()
