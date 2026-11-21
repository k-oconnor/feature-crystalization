"""Check frozen visualization weights, invariant flags, and numerical UI fixtures."""
import base64,json
from pathlib import Path
import numpy as np
import torch
from models.serial_addition import SerialAdder,encode
from tests.test_serial_certificate import verify
from analysis.symbolic_distillation import Q

def main():
    torch.set_num_threads(1)
    data=json.loads(Path('runs/serial_addition/visualization_data.json').read_text());fixtures=[];certificates=0
    for kind,d in data['models'].items():
        w=torch.from_numpy(np.frombuffer(base64.b64decode(d['packed']),dtype='<f4').copy().reshape(len(data['steps']),d['count']))
        m=SerialAdder(kind,d['width']).double();keys=list(m.state_dict());shapes=[p.shape for p in m.parameters()];sizes=[p.numel() for p in m.parameters()]
        for i,step in enumerate(data['steps']):
            state={k:p.reshape(s).double() for k,p,s in zip(keys,w[i].split(sizes),shapes)}
            if d['records'][i]['certified']:
                intervals={int(k):tuple(Q(z) for z in v) for k,v in d['records'][i]['intervals'].items()}
                assert verify(state,kind,intervals),(kind,step);certificates+=1
            if step not in [0,6750,7000,7250,7500,10000,50000]:continue
            m.load_state_dict(state)
            for a,b,bits in [(7,1,4),(255,1,8)]:
                x=encode(torch.tensor([a]),torch.tensor([b]),bits).double()
                with torch.no_grad():p,h=m(x,return_states=True)
                fixtures.append(dict(kind=kind,step=step,a=format(a,f'0{bits}b'),b=format(b,f'0{bits}b'),p=p[0].tolist(),h=h[0,:,0].tolist()))
    Path('.tools').mkdir(exist_ok=True);Path('.tools/adder-fixtures.json').write_text(json.dumps(fixtures))
    print('PASS:',certificates,'visualized invariant certificates; generated',len(fixtures),'independent PyTorch sequence fixtures')

if __name__=='__main__':main()
