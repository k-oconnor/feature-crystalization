"""Instrument Kitouni's original MLP without changing its training computation.

Source: https://github.com/okitouni/simple-grokking
Pinned revision: 8ff526cb39d1c9d21ecf2892550c9759916104d3
Clone into ext/simple-grokking before running this module.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

REVISION = "8ff526cb39d1c9d21ecf2892550c9759916104d3"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["grokking", "comprehension"], default="grokking")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    root = Path(__file__).resolve().parents[1]
    source = root / "ext/simple-grokking"
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Expected upstream revision {REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(source), "diff", "HEAD", "--", "train.py"], text=True):
        raise RuntimeError("Upstream training source has local edits")
    sys.path.insert(0, str(source))
    original_argv = sys.argv
    sys.argv = [str(source / "train.py")] + (["--grok"] if args.mode == "grokking" else [])
    spec = importlib.util.spec_from_file_location("upstream_grokking", source / "train.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    sys.argv = original_argv
    m, opt = upstream.model, upstream.optimizer
    out = root / "runs/mlp_grokking_control" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.jsonl").exists():
        raise RuntimeError(f"Refusing to overwrite {out}")
    protocol = dict(source="https://github.com/okitouni/simple-grokking", revision=revision,
                    source_sha256=hashlib.sha256((source / "train.py").read_bytes()).hexdigest(),
                    seed=2, modulus=53, train_count=len(upstream.X_train), heldout_count=len(upstream.X_val),
                    parameters=sum(p.numel() for p in m.parameters()), steps=args.steps,
                    optimizer="AdamW", lr=upstream.learning_rate, weight_decay=upstream.weight_decay,
                    betas=opt.defaults["betas"], eps=opt.defaults["eps"], torch=torch.__version__,
                    threads=args.threads, device="cpu", loss="cross_entropy", batch="full",
                    changes="Instrumentation only; metrics evaluated consistently after updates. No upstream dependency versions specified.")
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    torch.save(dict(X_train=upstream.X_train, y_train=upstream.y_train,
                    X_heldout=upstream.X_val, y_heldout=upstream.y_val), out / "split.pt")
    start = time.time()
    first = {}

    def save(step, name):
        torch.save(dict(step=step, model=m.state_dict(), optimizer=opt.state_dict(),
                        rng=torch.get_rng_state(), protocol=protocol), out / name)

    with (out / "metrics.jsonl").open("w", buffering=1) as log:
        for step in range(args.steps + 1):
            if step:
                opt.zero_grad()
                loss = upstream.criterion(m(upstream.X_train), upstream.y_train)
                loss.backward()
                opt.step()
            if step % 10 == 0:
                row = dict(step=step, elapsed=time.time() - start)
                with torch.no_grad():
                    for label, x, y in [("train", upstream.X_train, upstream.y_train),
                                        ("heldout", upstream.X_val, upstream.y_val)]:
                        logits = m(x)
                        row[label + "_loss"] = upstream.criterion(logits, y).item()
                        row[label + "_errors"] = (logits.argmax(1) != y).sum().item()
                        row[label + "_accuracy"] = 1 - row[label + "_errors"] / len(y)
                        for threshold in [0.99, 1.0]:
                            key = f"{label}_{threshold}"
                            if key not in first and row[label + "_accuracy"] >= threshold:
                                first[key] = step
                                save(step, f"first_{key}.pt")
                    row["weight_norm"] = sum(p.square().sum().item() for p in m.parameters()) ** 0.5
                log.write(json.dumps(row) + "\n")
                if step % 500 == 0:
                    print(json.dumps(row), flush=True)
            if step % 100 == 0:
                save(step, f"step_{step:06d}.pt")
        save(args.steps, "final.pt")
    (out / "summary.json").write_text(json.dumps(dict(first_observed=first, final=row), indent=2))


if __name__ == "__main__":
    main()
