import json
from concurrent.futures import ProcessPoolExecutor
from experiments.train_restricted import run

if __name__ == '__main__':
    configs = []
    for st in [False, True]:
        for cw in [.06, .1, .14]:
            for lr in [.0001,.001]:
                configs.append(dict(seed=0, clause_scale=cw, head_mass=1., lr=lr,
                                    straight_through=st, steps=10000, checkpoint_every=2000,
                                    out=f'runs/restricted_v2/search_{len(configs):02d}'))
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run, configs):
            print(json.dumps(result), flush=True)
