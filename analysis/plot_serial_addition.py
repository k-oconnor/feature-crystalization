"""Scientific summary of sum learning and carry-state formation."""
import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models.serial_addition import SerialAdder,targets

ROOT=Path('runs/serial_addition')

def main():
    torch.set_num_threads(1);fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for col,(name,seed) in enumerate([('logic_w32',2),('mlp_w16',0)]):
        folder=ROOT/name;rows=[json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
        for k,total,label in [('train',960,'Train:192 four-bit pairs'),('held',320,'Held-out:64 four-bit pairs'),('long',1088,'Monitor:64 sixteen-bit pairs')]:
            axs[0,col].plot([r['step'] for r in rows],[r['trials'][seed][k+'_errors']/total for r in rows],label=label)
        axs[0,col].set(title=f'{name}, seed{seed}',xlabel='Optimizer update',ylabel='Sum-bit error fraction')
        axs[0,col].set_xscale('symlog',linthresh=250)
        axs[0,col].legend(fontsize=8)
        ck=torch.load(folder/'latest.pt',weights_only=True);plan=json.loads((folder/'plan.json').read_text());m=SerialAdder(plan['kind'],plan['width']);m.load_state_dict({k:p[seed] for k,p in zip(m.state_dict(),ck['params'])})
        x=torch.nn.functional.pad(torch.randint(0,2,(256,64,2),generator=torch.Generator().manual_seed(12783)).float(),(0,0,0,1))
        with torch.no_grad():_,h=m(x,return_states=True)
        _,c=targets(x);h=h[:,1:,0].flatten();c=c[:,1:].flatten()
        for carry in [0,1]:axs[1,col].hist(h[c==carry].numpy(),bins=40,range=(0,1),alpha=.6,label=f'True carry {carry}')
        axs[1,col].set(title=f'Frozen state at update {ck["step"]}',xlabel='Learned scalar recurrent state',ylabel='State observations');axs[1,col].legend()
    fig.suptitle('Bit-serial addition: sum supervision only; carry labels used only for this diagnostic')
    fig.savefig(ROOT/'carry_learning.png',dpi=170);fig.savefig(ROOT/'carry_learning.pdf');plt.close(fig)

if __name__=='__main__':main()
