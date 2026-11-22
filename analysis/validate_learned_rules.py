"""Independent finite validation of a selected learned rule interpreter."""
import argparse,hashlib,json
from pathlib import Path
import torch
from models.learned_universal_ca import LearnedUniversalCA
from models.universal_ca import encode_rules
from models.sequence_rule30 import all_sequences
from tests.test_universal_ca import reference


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',default='logic');p.add_argument('--width',type=int,default=8)
    p.add_argument('--seed',type=int,default=1);p.add_argument('--step',type=int,default=2000);a=p.parse_args()
    torch.set_num_threads(1);root=Path('runs/learn_all_rules')/f'{a.kind}_w{a.width}';path=root/f'step_{a.step:06d}.pt'
    ck=torch.load(path,weights_only=True);m=LearnedUniversalCA(a.kind,a.width)
    m.load_state_dict(dict(zip(m.state_dict(),[v[a.seed] for v in ck['params']])));rules=torch.arange(256)
    tests={}
    for length in range(1,9):
        seq=all_sequences(length);x=seq.repeat(256,1);r=rules.repeat_interleave(len(seq));errors=0
        for start in range(0,len(x),256):
            z=x[start:start+256];rr=r[start:start+256]
            errors+=int(((m(z,encode_rules(rr))>=.5)!=reference(z,rr).bool()).sum())
        tests[f'exhaustive_length{length}']=dict(bit_errors=errors,bits=x.numel())
    x=torch.randint(0,2,(256,129),generator=torch.Generator().manual_seed(902671)).float();y=x.clone();errors=0
    for _ in range(64):
        # Feed actual soft network outputs back, without thresholding the state.
        x=m(x,encode_rules(rules));y=reference(y,rules)
        errors+=int(((x>=.5)!=y.bool()).sum())
    tests['fresh_soft_feedback_rollout']=dict(bit_errors=errors,bits=256*129*64,steps=64,width=129)
    x=torch.randint(0,2,(256,129),generator=torch.Generator().manual_seed(902671)).float();y=x.clone();errors=0
    for _ in range(64):
        x=(m(x,encode_rules(rules))>=.5).float();y=reference(y,rules)
        errors+=int((x!=y).sum())
    tests['fresh_binary_feedback_rollout']=dict(bit_errors=errors,bits=256*129*64,steps=64,width=129)
    result=dict(kind=a.kind,width=a.width,seed=a.seed,step=a.step,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        tests=tests,scope='Finite checks, not an arbitrary-length certificate. Initial checkpoint selected on monitoring performance. Fresh rollout seed902671.')
    dest=root/f'validation_seed{a.seed}_step{a.step}.json';dest.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
