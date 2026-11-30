"""Visualize CPU vs GPU execution timing and speedup from benchmark CSV output."""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_comparison_metrics(csv_file: Path) -> pd.DataFrame:
    """Load benchmark CSV and filter out transfer-only rows with zero CPU baseline."""
    df = pd.read_csv(csv_file)
    return df[df["CPU_Time_ms"] > 0].copy()


def plot_performance(csv_file: Path, output_dir: Path = Path("results")) -> bool:
    """Generate CPU vs GPU execution time and speedup bar charts from CSV metrics."""
    if not csv_file.exists():
        print(f"Error: {csv_file} not found. Run the C++ executable first.")
        return False

    output_dir.mkdir(parents=True, exist_ok=True)
    compare_df = load_comparison_metrics(csv_file)

    if compare_df.empty:
        print(f"Error: No comparable CPU/GPU operations found in {csv_file}.")
        return False

    # Plot 1: Execution Time Comparison
    plt.figure(figsize=(10, 6))
    x = range(len(compare_df["Operation"]))
    width = 0.35

    plt.bar([i - width / 2 for i in x], compare_df["CPU_Time_ms"], width, label="CPU (OpenCV)", color="skyblue")
    plt.bar([i + width / 2 for i in x], compare_df["GPU_Time_ms"], width, label="GPU (CUDA)", color="orange")

    plt.xlabel("Image Processing Operation")
    plt.ylabel("Execution Time (ms)")
    plt.title("CPU vs GPU Execution Time Comparison")
    plt.xticks(list(x), compare_df["Operation"], rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    time_chart_path = output_dir / "execution_time_comparison.png"
    plt.savefig(time_chart_path)
    plt.close()
    print(f"Saved {time_chart_path}")

    # Plot 2: Speedup Factor
    plt.figure(figsize=(10, 6))
    plt.bar(compare_df["Operation"], compare_df["Speedup"], color="lightgreen")
    plt.axhline(y=1, color="r", linestyle="--", label="1x Speedup (Baseline)")

    plt.xlabel("Image Processing Operation")
    plt.ylabel("Speedup Factor (CPU_Time / GPU_Time)")
    plt.title("GPU Acceleration Speedup")
    plt.xticks(rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    speedup_chart_path = output_dir / "speedup_factor.png"
    plt.savefig(speedup_chart_path)
    plt.close()
    print(f"Saved {speedup_chart_path}")

    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CPU vs GPU benchmark comparison charts.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("results/performance_metrics.csv"),
        help="Path to performance metrics CSV file (default: results/performance_metrics.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write generated PNG charts (default: results)",
    )
    args = parser.parse_args()
    plot_performance(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
