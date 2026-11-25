"""AMLworld (IBM synthetic AML, Altman et al. 2023) -> account-level directed graphs per time window.

Task: account (node) classification. Nodes are accounts keyed by (bank, account). Edges are
payments sender -> receiver, deduplicated to unique directed pairs per window; self-transfers
(e.g. Reinvestment) are removed from the graph and kept as a node feature.

Windows (whole days, no overlap): train 1-6 Sep 2022, val 7-8 Sep, test 9-10 Sep.
Transactions after 10 Sep are dropped: in HI-Small, 655 of the last 1,108 are laundering,
an end-of-simulation artifact that would make "is active after 10 Sep" a label leak.

Labels (per window, from that window's transactions only):
  rule "any":    account sent or received >= 1 laundering transaction
  rule "sender": account sent >= 1 laundering transaction
Features are computed from the same window's transactions (observable data only; the
laundering flag is never used as a feature). Each window is its own graph (inductive).
"""
from __future__ import annotations
import argparse, os, glob
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

FORMATS = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Reinvestment", "Wire"]
WINDOWS = {"train": ("2022-09-01", "2022-09-06"), "val": ("2022-09-07", "2022-09-08"),
           "test": ("2022-09-09", "2022-09-10")}


def read_trans(raw_dir: str, name="HI-Small") -> pd.DataFrame:
    hits = sorted(glob.glob(os.path.join(raw_dir, f"{name}_Trans.csv*")))
    hits = [h for h in hits if h.endswith((".csv", ".gz", ".zip"))]
    if not hits:
        raise FileNotFoundError(f"{name}_Trans.csv(.gz/.zip) not in {raw_dir}")
    df = pd.read_csv(hits[0], dtype={"From Bank": str, "To Bank": str, "Account": str, "Account.1": str})
    df.columns = ["ts", "fb", "fa", "tb", "ta", "amt_r", "cur_r", "amt_p", "cur_p", "fmt", "y"]
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    keys = pd.concat([df.fb + "_" + df.fa, df.tb + "_" + df.ta])
    codes, uniq = pd.factorize(keys)
    n = len(df)
    df["s"], df["d"] = codes[:n], codes[n:]
    df.attrs["n_accounts"] = len(uniq)
    return df


def _side_feats(tx, who, amt, other, prefix, n):
    """Aggregates for one side (sent or received) of each account in the window."""
    g = tx.groupby(who)
    la = np.log1p(tx[amt].values)
    tmp = pd.DataFrame({"k": tx[who].values, "la": la, "o": tx[other].values,
                        "x": (tx.cur_r != tx.cur_p).values.astype(float)})
    a = tmp.groupby("k").agg(cnt=("la", "size"), lsum=("la", "sum"), lmean=("la", "mean"),
                             lmax=("la", "max"), lstd=("la", "std"), uniq=("o", "nunique"), xcur=("x", "mean"))
    fm = pd.crosstab(tx[who], tx["fmt"]).reindex(columns=FORMATS, fill_value=0)
    fm = fm.div(fm.sum(1), axis=0).add_prefix("fmt_")
    out = a.join(fm).fillna(0.0)
    out["cnt"] = np.log1p(out["cnt"]); out["uniq"] = np.log1p(out["uniq"])
    return out.add_prefix(prefix)


def build_window(df, lo, hi, rule="any"):
    w = df[(df.ts >= lo) & (df.ts < pd.Timestamp(hi) + pd.Timedelta(days=1))]
    nodes = np.unique(np.concatenate([w.s.values, w.d.values]))
    gid2loc = pd.Series(np.arange(len(nodes)), index=nodes)
    n = len(nodes)
    self_mask = (w.s == w.d).values
    tx = w[~self_mask]
    # node features
    F = pd.DataFrame(index=nodes)
    F = F.join(_side_feats(tx, "s", "amt_p", "d", "out_", n)).join(_side_feats(tx, "d", "amt_r", "s", "in_", n))
    F["self_cnt"] = np.log1p(pd.Series(w[self_mask].s.values).value_counts().reindex(nodes, fill_value=0).values)
    t0 = w.ts.min()
    act = pd.concat([pd.DataFrame({"k": w.s, "t": w.ts}), pd.DataFrame({"k": w.d, "t": w.ts})])
    span = act.groupby("k").t.agg(["min", "max"])
    F["span_h"] = np.log1p((span["max"] - span["min"]).dt.total_seconds().reindex(nodes).values / 3600)
    F["n_active_days"] = act.assign(day=act.t.dt.date).groupby("k").day.nunique().reindex(nodes).values
    F = F.fillna(0.0)
    # labels
    L = w[w.y == 1]
    ill = set(L.s) | set(L.d) if rule == "any" else set(L.s)
    y = np.isin(nodes, list(ill)).astype(np.int64)
    # edges: unique directed pairs, no self loops; flag pairs that carry >= 1 laundering tx
    pe = tx.groupby(["s", "d"]).agg(laund=("y", "max"), cnt=("y", "size")).reset_index()
    ei = np.vstack([gid2loc[pe.s.values].values, gid2loc[pe.d.values].values])
    data = Data(x=torch.tensor(F.values, dtype=torch.float), edge_index=torch.tensor(ei, dtype=torch.long),
                y=torch.tensor(y), num_nodes=n)
    data.gid = torch.tensor(nodes)
    data.edge_laund = torch.tensor(pe.laund.values.astype(bool))
    data.edge_cnt = torch.tensor(pe.cnt.values)
    data.feat_names = list(F.columns)
    data.n_tx, data.n_laund_tx = int(len(w)), int(w.y.sum())
    return data


def load_amlworld(raw_dir, rule="any", name="HI-Small", cache=None):
    if cache and os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    df = read_trans(raw_dir, name)
    splits = {k: build_window(df, lo, hi, rule) for k, (lo, hi) in WINDOWS.items()}
    # standardise with train-window statistics only
    mu = splits["train"].x.mean(0); sd = splits["train"].x.std(0).clamp_min(1e-6)
    for d in splits.values():
        d.x_raw = d.x; d.x = (d.x - mu) / sd
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True); torch.save(splits, cache)
    return splits


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", default="data/amlworld")
    ap.add_argument("--rule", default="any"); a = ap.parse_args()
    S = load_amlworld(a.raw, a.rule, cache=f"data/processed/amlworld_{a.rule}.pt")
    for k, d in S.items():
        print(k, f"nodes {d.num_nodes:,} edges {d.edge_index.size(1):,} tx {d.n_tx:,} laund_tx {d.n_laund_tx} "
              f"illicit {int(d.y.sum()):,} ({100*d.y.float().mean():.2f}%) feats {d.x.size(1)}")
