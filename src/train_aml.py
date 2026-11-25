"""Stage 3/4 on AMLworld HI-Small: account classification, inductive time windows.

Same model zoo and settings as Elliptic (src/train.py) so results are comparable.
Train on the 1-6 Sep graph, early-stop/threshold on 7-8 Sep, test on 9-10 Sep.
Resumable: finished (model, rule, seed) runs in <out>/runs.csv are skipped.

  python src/train_aml.py --raw data/amlworld --rule any --device cuda
"""
from __future__ import annotations
import argparse, csv, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from amlworld import load_amlworld
from models import Net, graph_inputs
from train import MODELS, metrics, best_threshold


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def prep(d, dev):
    ei = d.edge_index
    ei_und, logdeg = graph_inputs(ei, d.num_nodes)
    return tuple(t.to(dev) for t in (d.x, ei, ei_und, logdeg))


def evaluate(pv, yv, pt, yt):
    thr = best_threshold(pv, yv)
    out = {"val_pr_auc": average_precision_score(yv, pv), "thr": thr}
    for name, th in [("@0.5", 0.5), ("@val", thr)]:
        for k, v in metrics(pt, yt, th).items():
            out[f"test_{k}{name}" if k not in ("pr_auc", "roc_auc") else f"test_{k}"] = v
    return out


def train_gnn(name, S, G, seed, a, dev):
    torch.manual_seed(seed); np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    kind, kw = MODELS[name]
    model = Net(kind, S["train"].x.size(1), hid=a.hid, **kw).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    ytr = S["train"].y.to(dev)
    w = torch.tensor([1.0, float((ytr == 0).sum() / (ytr == 1).sum())], device=dev)
    yv = S["val"].y.numpy()
    best, state, bad = -1, None, 0
    for ep in range(a.epochs):
        model.train(); opt.zero_grad()
        F.cross_entropy(model(*G["train"]), ytr, weight=w).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = torch.softmax(model(*G["val"]), 1)[:, 1].cpu().numpy()
        ap = average_precision_score(yv, pv)
        if ap > best:
            best, bad, state = ap, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(state); model.eval()
    with torch.no_grad():
        pv = torch.softmax(model(*G["val"]), 1)[:, 1].cpu().numpy()
        pt = torch.softmax(model(*G["test"]), 1)[:, 1].cpu().numpy()
        gates = [c.last_gates.cpu().numpy() for c in model.convs] if kind == "namix" else None
    return pv, pt, ep + 1, gates


def train_rf(S, seed):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed, class_weight="balanced_subsample",
                                min_samples_leaf=2)
    rf.fit(S["train"].x.numpy(), S["train"].y.numpy())
    return rf.predict_proba(S["val"].x.numpy())[:, 1], rf.predict_proba(S["test"].x.numpy())[:, 1]


def save_gates(gates, y, name, rule, seed, out):
    path = os.path.join(out, "gates.csv"); new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "rule", "seed", "layer", "class", "gate_self", "gate_in", "gate_out", "gate_nbr"])
        new and w.writeheader()
        for li, g in enumerate(gates):
            keys = ["self", "in", "out"] if g.shape[1] == 3 else ["self", "nbr"]
            for c, cn in [(1, "illicit"), (0, "licit")]:
                w.writerow({"model": name, "rule": rule, "seed": seed, "layer": li, "class": cn,
                            **{f"gate_{k}": float(v) for k, v in zip(keys, g[y == c].mean(0))}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/amlworld"); ap.add_argument("--rule", default="any")
    ap.add_argument("--out", default="results_aml"); ap.add_argument("--models", default="all")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=0.01); ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--hid", type=int, default=64)
    a = ap.parse_args()
    dev = pick_device(a.device)
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", flush=True)
    os.makedirs(a.out, exist_ok=True)
    S = load_amlworld(a.raw, a.rule, cache=f"data/processed/amlworld_{a.rule}.pt")
    G = {k: prep(d, dev) for k, d in S.items()}
    names = (["RF"] + list(MODELS)) if a.models == "all" else a.models.split("|")
    runs = os.path.join(a.out, "runs.csv"); done = set()
    if os.path.exists(runs):
        done = {(r["model"], r["rule"], r["seed"]) for r in csv.DictReader(open(runs))}
    yv, yt = S["val"].y.numpy(), S["test"].y.numpy()
    for name in names:
        for seed in [int(s) for s in a.seeds.split(",")]:
            if (name, a.rule, str(seed)) in done:
                continue
            t0 = time.time(); gates = None; ep = 0
            if name == "RF":
                pv, pt = train_rf(S, seed)
            else:
                pv, pt, ep, gates = train_gnn(name, S, G, seed, a, dev)
            row = {"model": name, "rule": a.rule, "seed": seed, "epochs": ep, "device": dev.type,
                   "secs": round(time.time() - t0, 1), **evaluate(pv, yv, pt, yt)}
            new = not os.path.exists(runs)
            with open(runs, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
            if gates is not None:
                save_gates(gates, yt, name, a.rule, seed, a.out)
            np.save(os.path.join(a.out, f"probs_{a.rule}_{name.split(' ')[0]}_s{seed}.npy"), pt.astype(np.float32))
            print(f"{a.rule} {name:28s} s{seed} ep{ep:3d} {row['secs']:7.1f}s PR-AUC {row['test_pr_auc']:.3f} "
                  f"F1@val {row['test_f1@val']:.3f}", flush=True)


if __name__ == "__main__":
    main()
