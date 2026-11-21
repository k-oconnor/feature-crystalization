"""Grokking with the real centaur-nrn BanditNRNModule (DNF) on k-sparse parity."""
import argparse, json, os, torch
from torch import nn
from nrn.modules.brn import BanditNRNModule

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ntrain", type=int, default=300)
    ap.add_argument("--layers", type=int, nargs="+", default=[64])
    ap.add_argument("--nsel", type=int, default=8)
    ap.add_argument("--winit", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); torch.manual_seed(a.seed)
    g = torch.Generator().manual_seed(a.seed)
    lab = lambda x: (x[:, :a.k].sum(1) % 2).float()
    xtr = torch.randint(0, 2, (a.ntrain, a.n), generator=g).float(); ytr = lab(xtr)
    xte = torch.randint(0, 2, (4000, a.n), generator=g).float(); yte = lab(xte)
    m = BanditNRNModule(a.n, 1, a.layers, [f"x{i}" for i in range(a.n)], a.nsel, a.nsel, a.nsel,
                        0.5, 1.96, 'dnf', False, a.winit, logits=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    bce = nn.BCEWithLogitsLoss(); log = []
    acc = lambda x, y: ((m(x).reshape(-1) > 0).float() == y).float().mean().item()
    for s in range(a.steps + 1):
        opt.zero_grad(); l = bce(m(xtr).reshape(-1), ytr); l.backward(); opt.step()
        if s % 500 == 0:
            r = dict(step=s, loss=round(l.item(), 4), tr=round(acc(xtr, ytr), 3), te=round(acc(xte, yte), 3)); log.append(r); print(r, flush=True)
    if a.out: json.dump(log, open(a.out, "w"))
main()
