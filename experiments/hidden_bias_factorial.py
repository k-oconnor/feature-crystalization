"""Hidden bias tie x activation, paired logical initial functions and free heads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import torch
from torch import nn
from experiments.activation_comparison import run, ACTIVATIONS


class HiddenBiasMLP(nn.Module):
    def __init__(self, activation, bias_mode, seed=2):
        super().__init__()
        self.activation, self.bias_mode = activation, bias_mode
        torch.manual_seed(seed)
        torch.randperm(2809)
        self.embedding = nn.Embedding(53,128)
        self.w = nn.Parameter(torch.empty(256,128).uniform_(-.006,.006))
        self.v = nn.Parameter(torch.empty(128,53).uniform_(-2/128,2/128))
        # Shared free head initialized to the earlier logical head's affine bias.
        self.bo = nn.Parameter((-self.v.detach()).clamp(min=0).sum(0))
        if bias_mode == 'free':
            self.bh = nn.Parameter(1-self.w.detach().clamp(min=0).sum(0))

    def stages(self,x,true_gradient=False):
        features = self.embedding(x).sigmoid().flatten(1)
        bh = 1-self.w.clamp(min=0).sum(0) if self.bias_mode=='tied' else self.bh
        z = features @ self.w + bh
        if self.activation=='relu':
            h=z.relu()
        elif self.activation=='clipped' or true_gradient:
            h=z.clamp(0,1)
        else:
            h=z.clamp(0,1).detach()+(z-z.detach())
        return h @ self.v + self.bo,z,h

    def forward(self,x):
        return self.stages(x)[0]


def trial(c):
    torch.set_num_threads(1)
    return run(c,model=HiddenBiasMLP(c['activation'],c['bias_mode'],c['seed']))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--root',default='runs/hidden_bias_factorial')
    a=p.parse_args()
    root=Path(a.root)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():
        raise FileExistsError(root)
    configs=[dict(activation=act,bias_mode=bias,seed=seed,lr=lr,steps=a.steps,init='matched_logic',
                  out=str(root/f'{bias}_{act}_lr{lr:g}_s{seed}'))
             for seed,lr,bias,act in itertools.product([2,3,4],[.003,.03],['tied','free'],ACTIVATIONS)]
    (root/'plan.json').write_text(json.dumps(dict(configs=configs,
        question='Effect of hidden bias tie and activation under matched logical initialization.',
        inputs='Shared sigmoid-bounded learned embedding in every arm. This differs from the preceding unbounded-input activation sweep.',
        hidden='256 inputs, 128 units; weights uniform +-0.006. Tied b=1-sum(positive W); free b initialized to the same value.',
        head='128 -> 53, free linear weights and bias, no output clamp/logit. Weights uniform +-2/128; bias initialized to sum negative magnitudes.',
        parameters={'tied':46389,'free':46517},
        fixed='Original modulo-53 split, full-batch AdamW lr per condition, weight decay 0.03 on all parameters; seed pairs share initial tensors and forward functions.',
        caveats='Released hidden biases are also subject to AdamW decay; the contrast changes parameterization and its induced regularization, not only function class. Three initialization seeds, one split, 10k finite budget.',
        expected_identity='On bounded inputs, tied ReLU equals tied clipped ReLU in real arithmetic; gradients agree away from kinks. This is a consistency control, not an independent expressive architecture.'),indent=2))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(trial,configs))


if __name__=='__main__':
    main()
