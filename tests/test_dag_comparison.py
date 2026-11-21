"""Verify packed browser data and produce numerical fixtures for UI checks."""
import base64
import json
import re
import tempfile
from pathlib import Path
import numpy as np
import torch
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences
from analysis.symbolic_distillation import distill

def main():
    torch.set_num_threads(1)
    root=Path('runs/rule30_weight_space')
    html=Path('docs/weighted-dag.html').read_text(encoding='utf-8')
    data=json.loads(re.search(r'const data=(.*?),root=document',html).group(1))
    fixtures=[]
    for kind,seed,init,file in [('logic',8,'positive0.25','trajectory.pt'),('mlp',6,'default','mlp_trajectory.pt')]:
        weights=torch.load(root/file,weights_only=True)['weights']
        packed=np.frombuffer(base64.b64decode(data[kind]['packed']),dtype='<f4').reshape(2001,-1)
        assert np.array_equal(packed,weights.numpy())
        m=make(kind,1,1,2,seed,init).double();shapes=[p.shape for p in m.parameters()];sizes=[p.numel() for p in m.parameters()];keys=list(m.state_dict())
        with torch.no_grad(),tempfile.TemporaryDirectory() as tmp:
            for step in [0,279,509,510,641,642,1250,2000]:
                state={k:v.reshape(s).double() for k,v,s in zip(keys,weights[step].split(sizes),shapes)}
                m.load_state_dict(state);x=all_sequences(3).double();f=m.features(x)[:,1];h=m.decoder.representations(f);y=m.decoder(f).flatten()
                fixtures.append(dict(kind=kind,step=step,output=y.tolist(),hidden=h.tolist()))
                if step in [1250,2000]:
                    p=Path(tmp)/'model.pt';torch.save(dict(model=state),p);assert distill(kind,p)['exact_certificate']
    Path('.tools').mkdir(exist_ok=True)
    Path('.tools/dag-fixtures.json').write_text(json.dumps(fixtures))
    print('PASS: exact packed weights for both trajectories, late certificates, and 128 probe fixtures')

if __name__=='__main__':main()
