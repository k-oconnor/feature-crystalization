import json, random, sys, warnings, torch
from multiprocessing import Pool
from archive.bandit_run import run, BASE
warnings.filterwarnings("ignore")
def w(c): torch.set_num_threads(1); warnings.filterwarnings("ignore"); return run(c)
def sample(i):
    r=random.Random(5000+i); c=dict(BASE,task="dnf")
    c.update(ntrain=r.choice([150,300]),layers=r.choice([[16],[32],[64],[128],[64,32,16]]),nsel=r.choice([3,4,6,8]),
      neg=r.choice([False,True]),cw=r.choice([0.2,0.5,1.0,2.0]),head=r.choice(["pos","signed","const"]),hs=r.choice([0.05,0.3,1.0]),
      lr=r.choice([1e-2,3e-2,1e-1]),wd=r.choice([0.0,0.01,0.1]),q=r.choice([0.3,0.5,0.7,0.9]),delta=r.choice([1.0,2.0,5.0]),
      prune_every=r.choice([0,0,50,100,250]),prune_until=r.choice([2000,3000,4000]),steps=4000)
    return c
if __name__=="__main__":
    N=int(sys.argv[1]); cfgs=[sample(i) for i in range(N)]
    with Pool(8) as p, open("runs/s5.jsonl","a") as f:
        for r in p.imap_unordered(w,cfgs): f.write(json.dumps(r)+"\n"); f.flush()
