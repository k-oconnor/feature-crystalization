"""Export the completed minimum-size search and learned-circuit bounds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('runs/minimal_sequence')
results=[]
for folder in sorted(root.iterdir()):
    if not folder.is_dir() or not (folder/'summary.json').exists():continue
    summary=json.loads((folder/'summary.json').read_text())
    winners=[json.loads(s) for s in (folder/'winners.jsonl').read_text().splitlines()] if (folder/'winners.jsonl').exists() else []
    for init in sorted({c['init'] for c in summary['plan']['configs']}):
        cs=[c for c in summary['plan']['configs'] if c['init']==init]
        good=[w for w in winners if w['config']['init']==init]
        results.append(dict(folder=str(folder),kind=cs[0]['kind'],parameters=summary['plan']['parameters'],init=init,
            successes=len(good),trials=len(cs),steps=summary['completed_steps'],seeds=[w['config']['seed'] for w in good]))
(root/'search_summary.json').write_text(json.dumps(results,indent=2))
certs=json.loads((root/'certificates.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for i,c in enumerate(certs):
    interior=[v for v in c['certificate']['cases'] if v['left'] is not None and v['right'] is not None]
    center=[(v['lower']+v['upper'])/2 for v in interior]
    error=[(v['upper']-v['lower'])/2 for v in interior]
    axs[0].errorbar([k+(-.06 if i==0 else .06) for k in range(8)],center,yerr=error,fmt='o-',
        label=f"{c['kind'].upper()}: {c['parameters']} parameters",capsize=3)
axs[0].axhline(.5,color='black',linewidth=.8)
axs[0].set(xticks=range(8),xticklabels=[f'{i:03b}' for i in range(8)],xlabel='Left / center / right bits',
    ylabel='Prediction bounds over all preceding recurrent states',title='Learned minimum-size circuits')
axs[0].legend(fontsize=9)
chosen=[r for r in results if (r['kind']=='mlp' and r['parameters']==16) or (r['parameters']==11 and r['init'].startswith('positive'))]
labels=[('Logic '+r['init'].replace('positive','positive heads, scale ')) if r['kind']=='logic' else 'MLP '+r['init'] for r in chosen]
bars=axs[1].barh(labels,[r['successes']/r['trials'] for r in chosen])
for b,r in zip(bars,chosen):axs[1].text(b.get_width()+.015,b.get_y()+b.get_height()/2,f"{r['successes']}/{r['trials']}",va='center')
axs[1].set(xlim=(0,1),xlabel='Fraction with a validated learned checkpoint',title='Smallest size does not mean reliable optimization')
fig.suptitle('Rule-30: minima within the tested dense recurrent architecture families\nRandom-start Adam, learning rate 0.003, up to 5,000 updates; no hand-set solution weights')
fig.savefig(root/'minimum_networks.png',dpi=180);fig.savefig(root/'minimum_networks.pdf')
for r in results:print(r['kind'],r['parameters'],r['init'],f"{r['successes']}/{r['trials']}")
