"""Plot the published MLP positive control, including incomplete runs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path("runs/mlp_grokking_control")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    for col, mode in enumerate(["grokking", "comprehension"]):
        rows = [json.loads(line) for line in (root / mode / "metrics.jsonl").read_text().splitlines() if line.strip()]
        protocol = json.loads((root / mode / "protocol.json").read_text())
        for subset, color in [("train", "#2563eb"), ("heldout", "#e66c24")]:
            axes[0, col].plot([r["step"] for r in rows], [r[subset + "_accuracy"] * 100 for r in rows], label=subset, color=color)
            axes[1, col].semilogy([r["step"] for r in rows], [r[subset + "_loss"] for r in rows], label=subset, color=color)
        axes[0, col].set_title(f"AdamW weight decay {protocol['weight_decay']} | seed 2")
        axes[0, col].set_ylim(-2, 102)
        axes[0, col].legend()
        axes[1, col].set_xlabel("Optimizer updates")
        for ax in axes[:, col]:
            ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylabel("Cross-entropy")
    fig.suptitle("Published MLP control: addition modulo 53\nKitouni simple-grokking; original model, split, initialization and optimizer")
    fig.tight_layout()
    fig.savefig(root / "curves.png", dpi=180)
    fig.savefig(root / "curves.pdf")


if __name__ == "__main__":
    main()
