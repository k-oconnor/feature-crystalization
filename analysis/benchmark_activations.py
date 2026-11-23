"""Serial CPU update benchmark; run before the concurrent training sweep."""
import json
from pathlib import Path
import platform
import statistics
import time
import torch
from torch.nn import functional as F
from experiments.activation_comparison import ActivationMLP, ACTIVATIONS


def main():
    torch.set_num_threads(1)
    d=torch.load('runs/mlp_grokking_control/grokking/split.pt',weights_only=True)
    rows=[]
    # Rotate order across repeats to reduce order/temperature confounding.
    for repeat in range(3):
        order=ACTIVATIONS[repeat:]+ACTIVATIONS[:repeat]
        for act in order:
            m=ActivationMLP(act)
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.03)
            def update():
                opt.zero_grad()
                F.cross_entropy(m(d['X_train']),d['y_train']).backward()
                opt.step()
            for _ in range(30):
                update()
            start=time.perf_counter()
            for _ in range(300):
                update()
            rows.append(dict(activation=act,repeat=repeat,milliseconds_per_update=(time.perf_counter()-start)*1000/300))
    report=dict(torch=torch.__version__,platform=platform.platform(),processor=platform.processor(),
                threads=1,batch=1685,warmup=30,updates_per_repeat=300,rows=rows,
                median_ms={a:statistics.median(r['milliseconds_per_update'] for r in rows if r['activation']==a) for a in ACTIVATIONS},
                scope='Sequential full-batch CPU training updates, no evaluation or checkpoint IO; machine-specific benchmark, not a universal speed ranking.')
    root=Path('runs/activation_comparison')
    root.mkdir(parents=True,exist_ok=True)
    (root/'benchmark.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
