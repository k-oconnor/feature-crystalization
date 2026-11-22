"""Embed the verified fixed network into a standalone browser explorer."""
import json
from pathlib import Path

def main():
    root=Path('runs/universal_ca')
    payload=dict(weights=json.loads((root/'weights.json').read_text()),verification=json.loads((root/'verification.json').read_text()))
    source=Path('docs/universal-ca-template.html').read_text(encoding='utf-8')
    Path('docs/universal-ca.html').write_text(source.replace('__NETWORK_DATA__',json.dumps(payload)),encoding='utf-8')
    print('Built docs/universal-ca.html')

if __name__=='__main__':main()
