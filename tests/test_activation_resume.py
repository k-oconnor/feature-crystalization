"""Replay an archived 9k checkpoint to 10k through the actual resume path."""
import json
from pathlib import Path
import tempfile
import torch
from experiments.hidden_bias_factorial import trial


def equal(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            equal(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            equal(x,y)
    else:
        assert a==b


def main():
    source=Path('runs/hidden_bias_factorial/tied_relu_lr0.003_s2')
    c=json.loads((source/'config.json').read_text())
    with tempfile.TemporaryDirectory(prefix='resume_check_',dir='runs') as tmp:
        c.update(out=tmp,steps=10000,resume_from=str(source/'step_009000.pt'))
        trial(c)
        replay=torch.load(Path(tmp)/'step_010000.pt',weights_only=False)
        expected=torch.load(source/'step_010000.pt',weights_only=False)
        for key in ['model','optimizer','rng']:
            equal(replay[key],expected[key])
        rows=[json.loads(s) for s in (Path(tmp)/'metrics.jsonl').read_text().splitlines()]
        assert len({r['step'] for r in rows})==len(rows)
        assert rows[-1]['step']==10000
    print('PASS: 9k->10k replay reproduces every model/AdamW/RNG tensor bitwise; inherited metrics contain no duplicate steps')


if __name__=='__main__':
    main()
