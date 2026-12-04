"""Show head crops of a few turtles across years, as the models see the data.

Picks identities that appear in both the filtered training and validation
splits and whose training photographs span the most years. For each one it
shows three training crops (earliest, middle and latest year) and one
validation crop, labelled with year and clarity. This illustrates the task:
the same face pattern must be matched across years, lighting and viewpoint.

Writes figures/dataset_examples.png. Uses no model and no test images.

Run from the repo root:
  python -m scripts.plot_dataset_examples
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt  # noqa: E402
from torchvision import transforms  # noqa: E402

from dataset import SeaTurtleDataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--identities", type=int, default=4, help="number of turtles (rows)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def indices_by_identity(dataset):
    """Map each identity to the dataset indices of its images, oldest first."""
    groups = {}
    for index, row in enumerate(dataset.rows):
        groups.setdefault(row["identity"], []).append(index)
    for indices in groups.values():
        indices.sort(key=lambda i: dataset.rows[i]["timestamp"])
    return groups


def choose_identities(train_groups, train_data, valid_groups, count):
    """Pick the identities with validation images whose training years span the most.

    Ties are broken by identity name so the choice is always the same.
    """
    def year_span(identity):
        """Years between an identity's oldest and newest training photo."""
        years = [int(train_data.rows[i]["year"]) for i in train_groups[identity]]
        return max(years) - min(years)

    candidates = [identity for identity in valid_groups
                  if identity in train_groups and len(train_groups[identity]) >= 3]
    candidates.sort(key=lambda identity: (-year_span(identity), identity))
    return candidates[:count]


def main():
    """Lay out one row per chosen turtle: three training crops and one validation crop."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # untransformed head crops from the same filtered subset the models use
    train_data = SeaTurtleDataset(split="train", quality_filter=True)
    valid_data = SeaTurtleDataset(split="valid", quality_filter=True)
    train_groups = indices_by_identity(train_data)
    valid_groups = indices_by_identity(valid_data)
    identities = choose_identities(train_groups, train_data, valid_groups, args.identities)

    # same square resize the models use, so the figure shows the model input
    resize = transforms.Resize((224, 224))
    # size the figure for one report column
    figure, axes = plt.subplots(len(identities), 4, figsize=(3.4, 0.95 * len(identities) + 0.2))

    for row, identity in enumerate(identities):
        train_indices = train_groups[identity]
        # earliest, middle and latest training photograph of this turtle
        picks = [(train_data, train_indices[0], "train"),
                 (train_data, train_indices[len(train_indices) // 2], "train"),
                 (train_data, train_indices[-1], "train"),
                 (valid_data, valid_groups[identity][0], "valid")]

        for column, (data, index, split) in enumerate(picks):
            image, _ = data[index]
            meta = data.rows[index]
            axis = axes[row, column]
            axis.imshow(resize(image))
            axis.set_title(f"{split} {meta['year']}, cl. {meta['clarity']}", fontsize=5.5, pad=2)
            axis.set_xticks([])
            axis.set_yticks([])
            # the validation query gets an orange frame
            if split == "valid":
                for spine in axis.spines.values():
                    spine.set_edgecolor("tab:orange")
                    spine.set_linewidth(1.5)
        axes[row, 0].set_ylabel(identity, fontsize=6.5)

    figure.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    figure.savefig(args.output_dir / "dataset_examples.png", dpi=300)
    plt.close(figure)
    print(f"Identities: {', '.join(identities)}")
    print(f"Wrote {args.output_dir / 'dataset_examples.png'}")


if __name__ == "__main__":
    main()
