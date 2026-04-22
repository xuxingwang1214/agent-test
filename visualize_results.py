import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent
    results_dir = root / "results"
    summary_path = results_dir / "smoke_summary.json"
    detail_path = results_dir / "smoke_predictions.csv"

    if not summary_path.exists() or not detail_path.exists():
        raise FileNotFoundError("Missing results files. Please run benchmark first.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    df = pd.read_csv(detail_path)

    exact_match = float(summary.get("exact_match", summary.get("accuracy", 0.0)))
    contains_match = summary.get("contains_match", None)
    contains_match = float(contains_match) if contains_match is not None else None
    api_used = bool(summary.get("api_used", False))

    total = int(summary.get("num_samples", len(df)))
    correct = int(df["correct"].sum()) if "correct" in df.columns else int(round(exact_match * total))
    wrong = max(total - correct, 0)

    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)

    # Panel 1: exact match.
    axes[0].bar(["exact_match"], [exact_match * 100], color="#2E7D32", width=0.55)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percent")
    axes[0].set_title(f"Exact Match = {exact_match * 100:.1f}%")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 2: contains match and API status.
    x = ["contains_match"]
    y = [contains_match * 100 if contains_match is not None else 0]
    axes[1].bar(x, y, color="#6A1B9A", width=0.55)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Percent")
    api_text = "API: ON" if api_used else "API: OFF"
    axes[1].set_title(f"Contains Match = {y[0]:.1f}% | {api_text}")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 3: correct vs wrong counts.
    axes[2].bar(["Correct", "Wrong"], [correct, wrong], color=["#1565C0", "#C62828"], width=0.55)
    axes[2].set_title("Sample Outcomes")
    axes[2].set_ylabel("Count")
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        f"{summary.get('benchmark', 'Benchmark')} | mode={summary.get('mode', 'unknown')} | n={total}",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])

    out_png = results_dir / "benchmark_visualization.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    print(f"[OK] Visualization saved: {out_png}")


if __name__ == "__main__":
    main()
