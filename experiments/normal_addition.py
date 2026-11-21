"""Single-unit ordinary addition sanity check (no modulo or class heads).

For a,b in [0,M], encode x=(1/2+a/(2M), 1/2+b/(2M)).
A Lukasiewicz AND with weights (1,1) outputs (a+b)/(2M).
The input normalization and output scaling are fixed, not learned.
"""
import argparse
import json
from pathlib import Path
import torch
from torch import nn
from models.restricted_nrn import clamp01, signed_parts


class SingleConjunction(nn.Module):
    def __init__(self, init='signed', straight_through=False):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(2,1,dtype=torch.float64))
        self.straight_through = straight_through
        nn.init.uniform_(self.weights, -.2 if init=='signed' else 0., .2)

    def forward(self, x):
        pos, neg = signed_parts(self.weights)
        return clamp01(1-(1-x)@pos-x@neg,self.straight_through).squeeze(-1)


def encode(pairs, maximum):
    return .5+pairs/(2*maximum)


@torch.no_grad()
def metrics(model, pairs, maximum):
    prediction = 2*maximum*model(encode(pairs,maximum))
    error = prediction-pairs.sum(1)
    return dict(mae=error.abs().mean().item(), rmse=error.square().mean().sqrt().item(),
                max_abs_error=error.abs().max().item(), rounded_accuracy=(prediction.round()==pairs.sum(1)).double().mean().item())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='runs/normal_addition_v1')
    ap.add_argument('--steps',type=int,default=3000)
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.out)
    if (out/'results.json').exists():
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    maximum=96
    pairs=torch.cartesian_prod(torch.arange(97),torch.arange(97)).double()
    exact=SingleConjunction()
    with torch.no_grad(): exact.weights.fill_(1.)
    exact_metrics=metrics(exact,pairs,maximum)
    assert exact_metrics['max_abs_error'] < 1e-10
    # Verify against the installed package, not only our algebraic rewrite.
    from nrn.nn.blocks import LukasiewiczChannelAndBlock
    from nrn.nn.predicates import Predicates
    reference=LukasiewiczChannelAndBlock(1,2,1,2,'out_features',Predicates(['a','b']),'and').double()
    with torch.no_grad():
        reference.weights.fill_(1.)
        reference.mask.copy_(torch.tensor([[[0,1]]]))
        torch.testing.assert_close(reference(encode(pairs,maximum)).reshape(-1),exact(encode(pairs,maximum)),rtol=0,atol=1e-15)
    rows=[]
    for init in ['positive','signed']:
        for seed in range(5):
            torch.manual_seed(seed)
            order=torch.randperm(len(pairs),generator=torch.Generator().manual_seed(1000+seed))
            train,test=pairs[order[:128]],pairs[order[128:]]
            # Same examples per seed in both init conditions.
            model=SingleConjunction(init)
            initial_weights=model.weights.detach().flatten().tolist()
            optimizer=torch.optim.Adam(model.parameters(),lr=.01)
            x=encode(train,maximum)
            y=train.sum(1)/(2*maximum)
            curve=[]
            for step in range(args.steps+1):
                if step%100==0 or step==args.steps:
                    curve.append(dict(step=step,train=metrics(model,train,maximum)))
                if step==args.steps: break
                optimizer.zero_grad()
                loss=(model(x)-y).square().mean()
                loss.backward()
                optimizer.step()
            # Evaluate held-out integers and independent continuous inputs only at the end.
            continuous=torch.rand((4096,2),generator=torch.Generator().manual_seed(2000+seed),dtype=torch.float64)*maximum
            continuous_error=2*maximum*model(encode(continuous,maximum))-continuous.sum(1)
            row=dict(init=init,seed=seed,initial_weights=initial_weights,
                     final_weights=model.weights.detach().flatten().tolist(),
                     train=metrics(model,train,maximum),test=metrics(model,test,maximum),
                     continuous_mae=continuous_error.abs().mean().item(),curve=curve)
            rows.append(row)
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),
                            train_indices=order[:128],test_indices=order[128:]),out/f'{init}_{seed}.pt')
            with (out/'progress.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            print(json.dumps({key:value for key,value in row.items() if key!='curve'}),flush=True)
    result=dict(task='ordinary addition a+b, no modulo',range=[0,maximum],
                input_encoding='0.5 + operand/192',output_decoding='192 * conjunction',
                params=2,training_examples=128,heldout_integer_pairs=9281,steps=args.steps,
                optimizer='Adam lr=0.01; full batch; MSE; no weight decay; true clamp gradient',
                exact=exact_metrics,package_forward_verified=True,runs=rows)
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print('Exact construction:',exact_metrics,flush=True)


if __name__=='__main__':
    main()
