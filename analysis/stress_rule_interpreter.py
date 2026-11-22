"""Long-row and raw-feedback stress test of the learned 99-weight interpreter."""
import json,hashlib
from pathlib import Path
import torch
from models.learned_universal_ca import LearnedUniversalCA
from models.universal_ca import encode_rules
from tests.test_universal_ca import reference


@torch.no_grad()
def main():
    torch.set_num_threads(1);root=Path('runs/learn_all_rules/logic_w8');path=root/'step_100000.pt'
    ck=torch.load(path,weights_only=True);m=LearnedUniversalCA('logic',8)
    m.load_state_dict(dict(zip(m.state_dict(),[v[1] for v in ck['params']])));rules=torch.arange(256);bits=encode_rules(rules)
    g=torch.Generator().manual_seed(2026112401)
    x=torch.randint(0,2,(256,4096),generator=g).float();y=reference(x,rules);out=m(x,bits)
    report=dict(seed=1,step=100000,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        long_row=dict(width=4096,rules=256,bit_errors=int(((out>=.5)!=y.bool()).sum()),bits=y.numel()))
    x=torch.randint(0,2,(256,1025),generator=g).float();y=x.clone();errors=0
    for step in range(256):
        x=m(x,bits);y=reference(y,rules);errors+=int(((x>=.5)!=y.bool()).sum())
        if (step+1)%64==0:print('raw-feedback generations',step+1,'cumulative errors',errors,flush=True)
    report['raw_feedback']=dict(width=1025,generations=256,rules=256,bit_errors=errors,bits=256*1025*256)
    report['scope']='Finite float32 stress tests; raw outputs are fed back without thresholding. Fresh generator seed2026112401.'
    (root/'stress_seed1_step100000.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
