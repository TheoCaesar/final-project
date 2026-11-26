"""Post-hoc analysis of AMLworld runs (needs results_aml/probs_*.npy from train_aml.py).

1. Seed-averaged scores per model, and paired stratified bootstrap (over test accounts) of PR-AUC
   differences for the key contrasts (direction, node gate, NADir vs each baseline).
2. Per-laundering-pattern detection: for each pattern type in HI-Small_Patterns.txt, recall of the
   test-window accounts involved in it, at a top-k budget equal to the number of illicit test accounts.
Outputs <out>/analysis.md and <out>/analysis.json
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
sys.path.insert(0, os.path.dirname(__file__))
from amlworld import load_amlworld, read_trans

SHORT = {"RF": "RF", "MLP": "MLP", "GCN": "GCN", "GAT": "GAT", "SAGE": "SAGE", "DirGNN(a=0.5)": "DirGNN(a=0.5)",
         "Undir-Global": "Undir-Global", "CAGNN-style": "CAGNN-style (Undir-Node)", "Dir-Global": "Dir-Global",
         "NADir": "NADir (Dir-Node, proposed)"}
CONTRASTS = [("Dir-Global", "Undir-Global", "direction, global gate"),
             ("NADir", "CAGNN-style", "direction, node gate"),
             ("CAGNN-style", "Undir-Global", "node gate, undirected"),
             ("NADir", "Dir-Global", "node gate, directed"),
             ("DirGNN(a=0.5)", "SAGE", "direction, SAGE family"),
             ("NADir", "SAGE", "proposed vs SAGE"), ("NADir", "MLP", "proposed vs MLP"),
             ("SAGE", "MLP", "graph vs no graph")]


def seed_probs(res, rule):
    """model -> {seed: test probabilities}"""
    Q = {}
    for k in SHORT:
        for f in sorted(glob.glob(os.path.join(res, f"probs_{rule}_{k}_s*.npy"))):
            sd = int(re.search(r"_s(\d+)\.npy$", f).group(1))
            Q.setdefault(k, {})[sd] = np.load(f)
    return Q


def seed_avg(res, rule):
    return {k: np.mean(list(v.values()), 0) for k, v in seed_probs(res, rule).items()}


def _wap(order, y, w):
    """Average precision with per-sample weights, scores pre-sorted descending (order)."""
    yw = (y * w)[order]; ww = w[order]
    tp = np.cumsum(yw); n = np.cumsum(ww)
    return float((yw * tp / np.maximum(n, 1e-12)).sum() / max(yw.sum(), 1e-12))


def boot_diff(y, pa, pb, B=1000, seed=0):
    """Paired Poisson bootstrap (weights ~ Poisson(1) per test account) of the PR-AUC difference."""
    rng = np.random.default_rng(seed)
    oa, ob = np.argsort(-pa, kind="stable"), np.argsort(-pb, kind="stable")
    yf = y.astype(float)
    d = np.empty(B)
    for b in range(B):
        w = rng.poisson(1.0, len(y)).astype(float)
        d[b] = _wap(oa, yf, w) - _wap(ob, yf, w)
    obs = ap(y, pa) - ap(y, pb)
    return {"diff": float(obs), "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
            "p_le_0": float((d <= 0).mean())}


def boot_diff2(y, Qa, Qb, B=500, seed=0):
    """Two-level paired bootstrap of the PR-AUC difference between seed-averaged scores:
    resample seeds (shared seed indices for both models) and test accounts (Poisson weights).
    Captures training (seed) variance as well as test-set sampling."""
    rng = np.random.default_rng(seed)
    seeds = sorted(set(Qa) & set(Qb))
    A = np.stack([Qa[s_] for s_ in seeds]); Bm = np.stack([Qb[s_] for s_ in seeds])
    yf = y.astype(float); d = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(seeds), len(seeds))
        pa, pb = A[idx].mean(0), Bm[idx].mean(0)
        w = rng.poisson(1.0, len(y)).astype(float)
        d[b] = _wap(np.argsort(-pa, kind="stable"), yf, w) - _wap(np.argsort(-pb, kind="stable"), yf, w)
    return {"ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
            "p_le_0": float((d <= 0).mean()), "n_seeds": len(seeds)}


def per_seed(y, Qa, Qb):
    """Per-seed PR-AUC difference (same seed index); a weak paired check."""
    seeds = sorted(set(Qa) & set(Qb))
    d = np.array([ap(y, Qa[s_]) - ap(y, Qb[s_]) for s_ in seeds])
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            "n_pos": int((d > 0).sum()), "n": len(d)}


def parse_patterns(path):
    rows, cur = [], None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            cur = re.sub(r"^BEGIN LAUNDERING ATTEMPT - ", "", line).split(":")[0].strip()
        elif line.startswith("END LAUNDERING ATTEMPT"):
            cur = None
        elif cur and line:
            p = line.split(",")
            rows.append({"pattern": cur, "fb": p[1], "fa": p[2], "tb": p[3], "ta": p[4]})
    return pd.DataFrame(rows)


def pattern_recall(raw, rule, P, y, gid):
    pat = parse_patterns(os.path.join(raw, "HI-Small_Patterns.txt"))
    df = read_trans(raw)
    key = pd.concat([df.fb + "_" + df.fa, df.tb + "_" + df.ta]).values
    code = dict(zip(key, np.concatenate([df.s.values, df.d.values])))
    acc = []
    for _, r in pat.iterrows():
        for side, b, a in [("src", r.fb, r.fa), ("dst", r.tb, r.ta)]:
            if rule == "sender" and side == "dst":
                continue
            c = code.get(f"{b}_{a}")
            if c is not None:
                acc.append((r.pattern, c))
    acc = pd.DataFrame(acc, columns=["pattern", "gid"]).drop_duplicates()
    loc = pd.Series(np.arange(len(gid)), index=gid)
    acc = acc[acc.gid.isin(loc.index)]
    acc["loc"] = loc[acc.gid.values].values
    acc = acc[y[acc["loc"].values] == 1]  # involved accounts that are illicit in the test window
    k = int(y.sum())
    out = {}
    for m, p in P.items():
        top = np.zeros(len(p), bool); top[np.argsort(-p)[:k]] = True
        out[m] = acc.assign(hit=top[acc["loc"].values]).groupby("pattern").hit.mean().to_dict()
    counts = acc.groupby("pattern").size().to_dict()
    covered = float(np.isin(np.where(y == 1)[0], acc["loc"].values).mean())
    return out, counts, covered, k


def main():
    ap_ = argparse.ArgumentParser(); ap_.add_argument("--raw", default="data/amlworld")
    ap_.add_argument("--res", default="results_aml"); ap_.add_argument("--B", type=int, default=1000)
    ap_.add_argument("--B2", type=int, default=500, help="two-level bootstrap resamples")
    a = ap_.parse_args()
    R, L = {}, ["# AMLworld HI-Small — analysis of seed-averaged predictions\n",
                "Scores below average each model's test probabilities over its seeds, then score once (a seed ensemble),",
                "so they are slightly higher than the per-seed means in summary.md. Bootstrap: 1000 paired Poisson-weighted resamples of test accounts.\n"]
    for rule in ["any", "sender"]:
        S = load_amlworld(a.raw, rule, cache=f"data/processed/amlworld_{rule}.pt")
        y = S["test"].y.numpy(); gid = S["test"].gid.numpy()
        Q = seed_probs(a.res, rule)
        P = {k: np.mean(list(v.values()), 0) for k, v in Q.items()}
        ns = min(len(v) for v in Q.values())
        sc = {m: {"pr_auc": float(ap(y, p)), "roc_auc": float(auc(y, p))} for m, p in P.items()}
        ct = {}
        for x, b, lab in CONTRASTS:
            c = boot_diff(y, P[x], P[b], a.B)
            c["two_level"] = boot_diff2(y, Q[x], Q[b], a.B2)
            c["per_seed"] = per_seed(y, Q[x], Q[b])
            ct[f"{x} − {b} ({lab})"] = c
            print(rule, x, "vs", b, "done", flush=True)
        pr, cnt, cov, k = pattern_recall(a.raw, rule, P, y, gid)
        R[rule] = {"scores": sc, "contrasts": ct, "pattern_recall_topk": pr, "pattern_counts": cnt,
                   "illicit_covered_by_patterns": cov, "k": k}
        L += [f"\n## Rule `{rule}` (test illicit = {int(y.sum()):,} of {len(y):,})\n",
              "| model | PR-AUC (seed-avg) | ROC-AUC |", "|---|---|---|"]
        L += [f"| {SHORT[m]} | {v['pr_auc']:.3f} | {v['roc_auc']:.3f} |" for m, v in sc.items()]
        L += [f"\n**Paired PR-AUC differences ({ns} seeds per model)**. Test-only CI resamples test accounts; two-level CI also "
              "resamples seeds (training variance). Per-seed: mean ± sd of the same-seed difference, and the number of seeds where it is > 0.\n",
              "| contrast | Δ PR-AUC (seed-avg) | 95% CI test-only | 95% CI two-level | P(Δ ≤ 0) two-level | per-seed Δ | seeds > 0 |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {c} | {v['diff']:+.3f} | [{v['ci_lo']:+.3f}, {v['ci_hi']:+.3f}] | "
              f"[{v['two_level']['ci_lo']:+.3f}, {v['two_level']['ci_hi']:+.3f}] | {v['two_level']['p_le_0']:.3f} | "
              f"{v['per_seed']['mean']:+.3f} ± {v['per_seed']['sd']:.3f} | {v['per_seed']['n_pos']}/{v['per_seed']['n']} |" for c, v in ct.items()]
        pats = sorted(cnt, key=lambda z: -cnt[z])
        show = [m for m in ["MLP", "SAGE", "Undir-Global", "Dir-Global", "CAGNN-style", "NADir"] if m in pr]
        L += [f"\n**Recall by laundering pattern at a top-{k} budget** (accounts flagged = number of illicit test accounts; "
              f"{100*cov:.0f}% of illicit test accounts appear in the patterns file)\n",
              "| pattern | n accounts | " + " | ".join(show) + " |", "|---|---|" + "---|" * len(show)]
        for pt in pats:
            L.append(f"| {pt} | {cnt[pt]} | " + " | ".join(f"{pr[m].get(pt, float('nan')):.2f}" for m in show) + " |")
    os.makedirs(a.res, exist_ok=True)
    json.dump(R, open(os.path.join(a.res, "analysis.json"), "w", encoding="utf-8"), indent=2)
    open(os.path.join(a.res, "analysis.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    main()
