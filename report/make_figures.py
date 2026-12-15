"""Build the report figures from training histories.

Usage (from the repository root):
    python report/make_figures.py [SWEEP_RUNS_DIR]

SWEEP_RUNS_DIR holds the Problem 3 exploratory runs (default: runs/p3). Only
runs/baseline and runs/refinement are kept in the repository; curves whose
history is missing are skipped.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
SWEEPS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "p3"


def history(path):
    path = Path(path) / "history.json"
    if not path.exists():
        print(f"skip missing {path}")
        return None
    rows = json.loads(path.read_text())
    return [r["step"] for r in rows], [r["perplexity"] for r in rows]


def plot(curves, name, title, ylim=None, logy=False):
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for label, run, style in curves:
        data = history(run)
        if data is None:
            continue
        ax.plot(*data, style, label=label, linewidth=1.4)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation PPL")
    ax.set_title(title, fontsize=10)
    if logy:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {OUT / name}")


def main():
    plot([
        ("Baseline (Problem 2)", ROOT / "runs/baseline", "k-"),
        ("Final refined model (Problem 3)", ROOT / "runs/refinement", "C3-"),
    ], "baseline_vs_final.png", "Validation PPL during training", ylim=(4, 20))
    plot([
        ("Baseline: Post-LN, lr 3e-4", ROOT / "runs/baseline", "k-"),
        ("+ Pre-LN", SWEEPS / "pre_lr3e-4", "C0-"),
        ("+ lr 2e-3, warmup 200", SWEEPS / "pre_lr2e-3_wu200", "C1-"),
        ("+ RoPE", SWEEPS / "rope", "C2-"),
        ("+ dropout 0", SWEEPS / "rope_drop0", "C4-"),
        ("Post-LN again (final)", ROOT / "runs/refinement", "C3-"),
    ], "progression.png", "Problem 3: cumulative changes (seed 2026)", ylim=(4, 14))
    plot([
        ("Post-LN, lr 1e-3, warmup 50 (seed 2026)", SWEEPS / "post_lr1e-3", "C3-"),
        ("Post-LN, lr 1e-3, warmup 50 (seed 1)", SWEEPS / "diag_post_base_lr1e-3_s1", "C3--"),
        ("Post-LN, lr 1e-3, warmup 200", SWEEPS / "diag_post_base_lr1e-3_wu200", "C0-"),
        ("Pre-LN, lr 1e-3, warmup 50", SWEEPS / "pre_lr1e-3", "C2-"),
    ], "postln_collapse.png", "Baseline architecture at lr 1e-3: effect of warmup", logy=True)


if __name__ == "__main__":
    main()
