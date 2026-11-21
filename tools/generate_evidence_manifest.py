"""Hash the git-staged evidence (normalized bytes, independent of local EOLs)."""
import hashlib
import json
import subprocess
from pathlib import Path

paths=subprocess.check_output(['git','ls-files','-z']).decode().split('\0')
rows=[]
for path in sorted(p for p in paths if p.startswith('runs/')):
    raw=subprocess.check_output(['git','show',':'+path])
    rows.append(dict(path=path,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
Path('docs/evidence.json').write_text(json.dumps(dict(
    scope='Selected tracked evidence; SHA256 hashes git-staged bytes after line-ending normalization.',
    files=rows),indent=2)+'\n')
print(len(rows),'evidence files;',round(sum(r['bytes'] for r in rows)/1e6,2),'MB before git compression')
