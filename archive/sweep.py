"""Random hyperparameter sweep of real NRN (DNF) on k-sparse parity. Logs every config to JSONL."""
import json, random, sys, time, torch
from multiprocessing import Pool
from torch import nn
from nrn.modules.brn import BanditNRNModule

def run(cfg):
    torch.set_num_threads(1); torch.manual_seed(cfg["seed"])
    n, k = cfg["n"], cfg["k"]
    g = torch.Generator().manual_seed(cfg["seed"])
    lab = lambda x: (x[:, :k].sum(1) % 2).float()
    xtr = torch.randint(0, 2, (cfg["ntrain"], n), generator=g).float(); ytr = lab(xtr)
    xte = torch.randint(0, 2, (2000, n), generator=g).float(); yte = lab(xte)
    m = BanditNRNModule(n, 1, cfg["layers"], [f"x{i}" for i in range(n)], cfg["nsel"], cfg["nsel"], cfg["nsel"],
                        0.5, 1.96, 'dnf', cfg["neg"], cfg["winit"], logits=True)
    opt = (torch.optim.AdamW if cfg["opt"] == "adamw" else torch.optim.SGD)(
        m.parameters(), lr=cfg["lr"], **({"weight_decay": cfg["wd"]} if cfg["opt"] == "adamw" else {"momentum": 0.9, "weight_decay": cfg["wd"]}))
    bce = nn.BCEWithLogitsLoss(); acc = lambda x, y: ((m(x).reshape(-1) > 0).float() == y).float().mean().item()
    curve = []; t0 = time.time()
    for s in range(cfg["steps"] + 1):
        opt.zero_grad(); l = bce(m(xtr).reshape(-1), ytr); l.backward(); opt.step()
        if s % 250 == 0: curve.append((s, round(acc(xtr, ytr), 3), round(acc(xte, yte), 3)))
    return dict(cfg=cfg, curve=curve, final_tr=curve[-1][1], final_te=curve[-1][2],
                max_tr=max(c[1] for c in curve), max_te=max(c[2] for c in curve), secs=round(time.time() - t0))

def sample(seed):
    r = random.Random(seed)
    return dict(n=20, k=3, ntrain=r.choice([200, 400, 800]), seed=seed % 3,
                layers=r.choice([[64], [256], [1024], [128, 64, 32], [256, 128, 64]]),
                nsel=r.choice([3, 4, 6, 10]), neg=r.choice([False, True]),
                winit=r.choice([0.05, 0.2, 0.5, 1.0]), opt=r.choice(["adamw", "adamw", "sgd"]),
                lr=r.choice([1e-3, 3e-3, 1e-2, 3e-2]), wd=r.choice([0.0, 0.01, 0.1, 1.0]), steps=6000)

if __name__ == "__main__":
    N, W = int(sys.argv[1]), int(sys.argv[2])
    with Pool(W) as p, open("runs/sweep.jsonl", "a") as f:
        for r in p.imap_unordered(run, [sample(i) for i in range(N)]):
            f.write(json.dumps(r) + "\n"); f.flush()
