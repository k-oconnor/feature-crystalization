"""Regenerate the original fixed sequence datasets without launching training."""
import json
from pathlib import Path
import torch
from models.sequence_rule30 import all_sequences, rule30_step
from experiments.sequence_transition import SOURCE


def main():
    SOURCE.mkdir(parents=True, exist_ok=True)
    dest = SOURCE / 'data.pt'
    if dest.exists():
        print('Using existing', dest)
        return
    x = all_sequences(8)
    test_rng = torch.Generator().manual_seed(24680)
    test = torch.randint(0, 2, (1000, 1000), generator=test_rng).float()
    sample_rng = torch.Generator().manual_seed(56789)
    probes = {8:x[torch.randperm(256, generator=sample_rng)[:16]],
              100:torch.randint(0, 2, (2, 100), generator=sample_rng).float(), 1000:test[:1]}
    torch.save(dict(train=x, target=rule30_step(x), test1000=test, probes=probes), dest)
    config = SOURCE/'config.json'
    if not config.exists():
        c = json.loads(Path('configs/sequence_rule30.json').read_text())
        c.update(out=str(SOURCE), seed=0, lr=.0001)
        config.write_text(json.dumps(c, indent=2))
    print('Created', dest)


if __name__ == '__main__':
    main()
