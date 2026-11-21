"""Export selected frozen adder trajectories and per-checkpoint carry certificates."""
import base64,json
from pathlib import Path
import torch
from models.serial_addition import SerialAdder,targets
from analysis.serial_addition import certify

ROOT=Path('runs/serial_addition')

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    x=torch.nn.functional.pad(torch.randint(0,2,(64,64,2),generator=torch.Generator().manual_seed(44571)).float(),(0,0,0,1))
    _,carry=targets(x);carry=carry[:,1:].flatten()
    result=dict(steps=list(range(0,50001,250)),probe_seed=44571,models={})
    for kind,width,seed in [('logic',32,2),('mlp',16,0)]:
        folder=ROOT/f'{kind}_w{width}';model=SerialAdder(kind,width);keys=list(model.state_dict());weights=[];records=[]
        history={r['step']:r['trials'][seed] for r in map(json.loads,(folder/'metrics.jsonl').read_text().splitlines())}
        for step in result['steps']:
            ck=torch.load(folder/f'step_{step:06d}.pt',weights_only=True)
            state={k:v[seed] for k,v in zip(keys,ck['params'])};model.load_state_dict(state)
            weights.append(torch.cat([v.flatten() for v in state.values()]))
            _,h=model(x,return_states=True);h=h[:,1:,0].flatten()
            ranges=[[float(h[carry==c].min()),float(h[carry==c].max())] for c in [0,1]]
            proof=certify(model,ranges)
            r=dict(step=step,**history[step],ranges=ranges,certified=proof['certified'])
            if proof['certified']:r['intervals']={str(k):[str(v) for v in interval] for k,interval in proof['intervals'].items()}
            records.append(r)
        tensor=torch.stack(weights)
        result['models'][kind]=dict(width=width,seed=seed,count=tensor.shape[1],packed=base64.b64encode(tensor.numpy().astype('<f4').tobytes()).decode('ascii'),records=records)
        print(kind,'certified checkpoints',sum(r['certified'] for r in records),'first',next((r['step'] for r in records if r['certified']),None),flush=True)
    (ROOT/'visualization_data.json').write_text(json.dumps(result,separators=(',',':')))

if __name__=='__main__':main()
