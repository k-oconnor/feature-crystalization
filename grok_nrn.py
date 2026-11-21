"""Grokking in a Neural Reasoning Network (Lukasiewicz weighted-DNF block).

Skill A: k-sparse parity over n bits (tiny train set -> memorize, then grok).
Snapshots (weights + clause activations on a fixed probe set) are saved every
`snap_every` steps so representations can be frozen/compared before and after
the transition.

Usage: py -3.13 grok_nrn.py --out runs/a1
"""
import argparse, itertools, json, os, sys
import numpy as np, torch
from torch import nn

sys.path.insert(0, os.path.expanduser("~/OneDrive/Desktop/causal-predicate-invention/src"))
from causal_predicate_invention.network import WeightedDNFBlock  # noqa: E402


def make_data(n, rel, n_train, n_test, seed):
    g = torch.Generator().manual_seed(seed)
    def lab(x): return (x[:, rel].sum(1) % 2).float()
    xtr = torch.randint(0, 2, (n_train, n), generator=g).float()
    xte = torch.randint(0, 2, (n_test, n), generator=g).float()
    return xtr, lab(xtr), xte, lab(xte)


def acc(m, x, y):
    with torch.no_grad(): return ((m(x)[:, 0] > 0.5).float() == y).float().mean().item()


def clause_acts(m, x):
    with torch.no_grad():
        lit = m.literal(x)
        return torch.stack([c(lit) for c in m.clauses], -1)


def snapshot(m, probe):
    return dict(
        lam=m.literal.lam.detach().clone(),
        W=torch.stack([c.w for c in m.clauses]).detach().clone(),      # (C, n)
        head=m.heads[0].w.detach().clone(),                            # (C,)
        acts=clause_acts(m, probe),                                    # (P, C)
        out=m(probe).detach().clone(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--ntrain", type=int, default=300)
    ap.add_argument("--clauses", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--snap_every", type=int, default=250)
    ap.add_argument("--st", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    rel = list(range(a.k))  # relevant bits 0..k-1 (others are distractors)
    xtr, ytr, xte, yte = make_data(a.n, rel, a.ntrain, 5000, a.seed)
    probe = xte[:512]

    m = WeightedDNFBlock(a.n, a.clauses, 1)
    # lam is polarity; Literal already gives x / 1-x mix. init lam random so polarities can form
    with torch.no_grad():
        m.literal.lam.uniform_(0.3, 0.7)
        for c in m.clauses: c.w_raw.uniform_(0.0, 2.0 / a.n * 2)
    m.set_straight_through(bool(a.st))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
    bce = nn.BCEWithLogitsLoss()
    log, snaps = [], {}
    for step in range(a.steps + 1):
        opt.zero_grad()
        loss = bce(m.logits(xtr)[:, 0], ytr)
        loss.backward(); opt.step()
        if step % a.snap_every == 0:
            r = dict(step=step, loss=loss.item(), tr=acc(m, xtr, ytr), te=acc(m, xte, yte))
            log.append(r); snaps[step] = snapshot(m, probe)
            if step % (a.snap_every * 8) == 0: print(r, flush=True)
    torch.save(dict(snaps=snaps, probe=probe, rel=rel, args=vars(a)), os.path.join(a.out, "snaps.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"))


if __name__ == "__main__":
    main()
