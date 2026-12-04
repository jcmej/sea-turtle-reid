"""Plot per-epoch training loss and validation rank-1 for the ablation runs.

Reads metrics.csv (epoch, training_loss, validation_rank_1) written by
run_training in the notebook for each variant and writes:
  - figures/training_curves.png: validation rank-1 (left) and average
    ArcFace training loss on a log scale (right), one line per variant, with
    each variant's checkpointed epoch marked
  - figures/training_summary.csv: best epoch and score per variant, the
    final-epoch score, and the drop from best to final

Variants without a metrics.csv are skipped, so this also works before all
four runs are collected.

Run from the repo root:
  python plot_training_curves.py
  python plot_training_curves.py --metrics baseline=path/to/metrics.csv
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
VARIANTS = ("baseline", "channel_attention", "spatial_attention", "cbam")
DISPLAY_NAMES = {
    "baseline": "Baseline",
    "channel_attention": "Channel",
    "spatial_attention": "Spatial",
    "cbam": "CBAM",
}


def parse_args():
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--metrics", action="append", default=[], metavar="VARIANT=PATH",
                        help="metrics.csv for one variant; repeatable. Without it the newest "
                             "runs/<variant>/*/metrics.csv is used for every variant found")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def find_metrics(overrides):
    """Map each variant to a metrics.csv path, newest run unless given explicitly."""
    chosen = {}
    for item in overrides:
        variant, _, path = item.partition("=")
        if variant not in VARIANTS or not path:
            raise SystemExit(f"--metrics expects VARIANT=PATH with VARIANT in {VARIANTS}")
        chosen[variant] = Path(path)

    for variant in VARIANTS:
        if variant in chosen:
            continue
        # run folder names are timestamps, so sorting puts the newest last
        candidates = sorted((ROOT / "runs" / variant).glob("*/metrics.csv"))
        if candidates:
            chosen[variant] = candidates[-1]
        else:
            print(f"Skipping {variant}: no runs/{variant}/*/metrics.csv")
    return {variant: chosen[variant] for variant in VARIANTS if variant in chosen}


def read_metrics(path):
    """Return epochs, training losses and validation rank-1 values from one CSV."""
    epochs, losses, scores = [], [], []
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            epochs.append(int(row["epoch"]))
            losses.append(float(row["training_loss"]))
            scores.append(float(row["validation_rank_1"]))
    if not epochs:
        raise SystemExit(f"{path} has no epochs; was the run interrupted?")
    return epochs, losses, scores


def best_epoch(epochs, scores):
    """Return the checkpointed epoch: highest score, earlier epoch on a tie.

    This matches run_training, which only saves when the score strictly improves.
    """
    best_index = max(range(len(scores)), key=lambda i: (scores[i], -epochs[i]))
    return epochs[best_index], scores[best_index]


def main():
    """Read every available metrics.csv, then write the figure and the summary."""
    args = parse_args()
    paths = find_metrics(args.metrics)
    if not paths:
        raise SystemExit("No metrics.csv files found")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # sized for one column of a two-column paper (about 3.3 in wide), so text prints at ~7 pt
    plt.rcParams.update({"font.size": 7})
    figure, (score_axis, loss_axis) = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)
    summary_rows = []

    for variant, path in paths.items():
        epochs, losses, scores = read_metrics(path)
        top_epoch, top_score = best_epoch(epochs, scores)
        name = DISPLAY_NAMES[variant]

        # validation rank-1 as a percentage, with the saved checkpoint circled
        line, = score_axis.plot(epochs, [100 * s for s in scores], marker=".", label=name)
        score_axis.scatter([top_epoch], [100 * top_score], s=45, facecolors="none",
                           edgecolors=line.get_color(), linewidths=1.5, zorder=3)
        loss_axis.plot(epochs, losses, marker=".", color=line.get_color(), label=name)

        summary_rows.append({
            "variant": variant,
            "epochs": len(epochs),
            "best_epoch": top_epoch,
            "best_validation_rank_1": top_score,
            "final_validation_rank_1": scores[-1],
            "drop_best_to_final": top_score - scores[-1],
            "final_training_loss": losses[-1],
            "metrics_csv": str(path),
        })
        print(f"{name:8} best {top_score:.2%} at epoch {top_epoch} | "
              f"final {scores[-1]:.2%} | final loss {losses[-1]:.3f}")

    score_axis.set_ylabel("Validation rank-1 (%)")
    score_axis.set_title("Validation rank-1 (circle = saved checkpoint)", fontsize=7.5)
    score_axis.grid(alpha=0.3)
    score_axis.legend(fontsize=6.5, ncol=2)

    # loss falls from about 40 to about 0.1, so a log scale keeps late epochs readable
    loss_axis.set_yscale("log")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("ArcFace loss (log scale)")
    loss_axis.set_title("Average training loss", fontsize=7.5)
    loss_axis.grid(alpha=0.3, which="both")

    for axis in (score_axis, loss_axis):
        axis.set_xticks(range(1, max(row["epochs"] for row in summary_rows) + 1))

    figure.tight_layout()
    figure.savefig(args.output_dir / "training_curves.png", dpi=300)
    plt.close(figure)

    with (args.output_dir / "training_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote training_curves.png and training_summary.csv to {args.output_dir}")


if __name__ == "__main__":
    main()
