"""Report observed crossings and retention for the running CNF continuations."""
import json
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='runs/cnf_extended')
    args = parser.parse_args()
    root = Path(args.root)
    report = []
    for c in json.loads((root / 'plan.json').read_text())['configs']:
        path = Path(c['out']) / 'metrics.jsonl'
        if not path.exists():
            report.append(dict(seed=c['seed'], status='waiting_for_source',
                               target_steps=c['steps'], source=c['resume_from']))
            continue
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # Writer may be halfway through the final line.
        if not rows:
            continue
        perfect = [r for r in rows if r['heldout_errors'] == 0]
        joint_tail = None
        for r in reversed(rows):
            if r['train_errors'] or r['heldout_errors']:
                break
            joint_tail = r['step']
        report.append(dict(seed=c['seed'], step=rows[-1]['step'],
            target_steps=c['steps'], train_accuracy=rows[-1]['train_accuracy'],
            heldout_accuracy=rows[-1]['heldout_accuracy'],
            heldout_loss=rows[-1]['heldout_loss'],
            first_99=next((r['step'] for r in rows if r['heldout_accuracy'] >= .99), None),
            first_perfect=perfect[0]['step'] if perfect else None,
            imperfect_checks_after_first=sum(r['heldout_errors'] > 0 for r in rows
                if perfect and r['step'] > perfect[0]['step']),
            jointly_perfect_since=joint_tail,
            complete=(Path(c['out']) / 'summary.json').exists()))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
