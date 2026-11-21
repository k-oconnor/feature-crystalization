"""Embed measured checkpoints in the interactive weighted-DAG explainer."""
import json
import base64
from pathlib import Path
import torch

root=Path('runs/rule30_weight_space')
weights=torch.load(root/'trajectory.pt',weights_only=True)['weights']
rows=json.loads((root/'analysis.json').read_text())['rows']
assert len(rows)==len(weights)==2001
logic_analysis=json.loads((root/'analysis.json').read_text())
mlp_analysis=json.loads((root/'mlp_analysis.json').read_text())
mlp_weights=torch.load(root/'mlp_trajectory.pt',weights_only=True)['weights']
def packed(w):return base64.b64encode(w.numpy().astype('<f4').tobytes()).decode('ascii')
data=dict(logic=dict(packed=packed(weights),count=11,metrics=[[r['certified_margin'],r['train_errors']] for r in rows],deviation=logic_analysis['reference_max_abs_difference']),
          mlp=dict(packed=packed(mlp_weights),count=16,metrics=[[r['certified_logit_margin'],r['train_errors']] for r in mlp_analysis['rows']],deviation=mlp_analysis['reference_max_abs_difference'],first=mlp_analysis['first_certified']))
template=(root/'comparison-template.html').read_text(encoding='utf-8')
html=template.replace('__DAG_DATA__',json.dumps(data,separators=(',',':')))
assert len(html.encode())<1024**2
(root/'rule30-weighted-dag.html').write_text(html,encoding='utf-8')
docs=Path('docs');docs.mkdir(exist_ok=True)
style='''
:root {color-scheme:light dark;--background:#fff;--foreground:#17251f;--card:#f1f3f2;
--border:#cfd5d1;--muted-foreground:#58635b;--viz-series-1:#087f5b;--font-size-base:14px}
@media(prefers-color-scheme:dark){:root{--background:#151a17;--foreground:#eef4ef;--card:#222a25;
--border:#455249;--muted-foreground:#b1c0b6;--viz-series-1:#64c9a3}}
body{background:var(--background);color:var(--foreground);font:14px system-ui,sans-serif;
max-width:1280px;margin:24px auto;padding:0 16px} h2{font-size:22px;margin:0}
.text-small{font-size:12px}.text-muted{color:var(--muted-foreground)}
.btn,.form-select{font:inherit;color:var(--foreground);background:var(--background);
border:1px solid var(--border);border-radius:6px;padding:10px}
.btn[aria-pressed=true]{background:var(--foreground);color:var(--background)}
.form-range{width:100%;accent-color:var(--viz-series-1)}.form-select{display:block;width:100%;margin-top:6px}
.form-label{display:block}.viz-controls{display:block}.tabular-nums{font-variant-numeric:tabular-nums}
'''
(docs/'weighted-dag.html').write_text('<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1"><title>Rule30 logic and MLP comparison</title>'
    '<style>'+style+'</style></head><body>'+html+'</body></html>',encoding='utf-8')
print('Wrote interactive DAG:',len(html.encode()),'bytes; 2001 checkpoints')
