"""Small initial panel: three seeds at NRN-tested LR and a paper-LR control.

The paper's task is preserved; architecture, initialization, and monitoring
schedule are explicit adaptations. 7000 epochs are 14000 optimizer updates
with our exhaustive length-8 dataset and batch size 128, not a grokking cutoff.
"""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from experiments.train_sequence_rule30 import train


if __name__=='__main__':
    root=Path('runs/sequence_rule30_v1')
    root.mkdir(parents=True,exist_ok=True)
    base=json.loads(Path('configs/sequence_rule30.json').read_text())
    configs=[]
    for seed,lr in [(0,.0001),(0,.005),(1,.0001),(2,.0001)]:
        name=f'seed{seed}_lr{lr:g}'
        c=dict(base,seed=seed,lr=lr,out=str(root/name))
        c['differences_from_paper']='Recurrent AND/OR encoder and decoder replace tensor attention; fan-scaled signed-uniform initialization; explicit monitoring intervals; 7000 epochs without early stopping. Learning rate is specified separately.'
        configs.append(c)
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        training='Exhaustive 256 sequences of length 8; one update; zero boundaries',
        monitoring='1000 fixed sequences length 1000; 1000 fresh sequences length 100',
        parameters=99992,epoch_definition='2 optimizer updates',
        purpose='Initial task-reproduction/learnability panel, not a definitive grokking-duration limit.'),indent=2))
    print('Starting four sequence Rule-30 runs; two concurrent workers.',flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(train,c) for c in configs]
        for future in as_completed(futures):
            result=future.result()
            with (root/'summary.jsonl').open('a') as f: f.write(json.dumps(result)+'\n')
            print(json.dumps(result),flush=True)
