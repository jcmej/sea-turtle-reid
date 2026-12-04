"""Visualize where the spatial attention block looks, for spatial-only and CBAM.

For every validation query this script records the 7 x 7 spatial attention
weights produced after ResNet-50 layer4, then:
  1. figures/attention_examples.png: head crops with each model's attention
     map upsampled and overlaid, for queries both models match correctly and
     queries both models miss (rank-1 against the training gallery)
  2. figures/attention_mean.png: the average attention map over all
     validation queries for each model
  3. figures/attention_summary.csv: per-model numbers on how peaked the maps
     are, split by correct and incorrect queries, plus how similar the two
     models' maps are on the same image

The channel attention block has no spatial map, so only the two models that
contain SpatialAttention are shown. Only the validation split is used.

Run from the repo root:
  python visualize_attention.py
  python visualize_attention.py --checkpoint cbam=runs/cbam/<run>/best_model.pt
"""

import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without opening a window
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import transforms  # noqa: E402

from dataset import SeaTurtleDataset  # noqa: E402
from evaluate import IMAGE_TRANSFORM, collect_embeddings, find_checkpoints, load_model, pick_device  # noqa: E402
from models import SpatialAttention  # noqa: E402

ROOT = Path(__file__).resolve().parent
SPATIAL_VARIANTS = ("spatial_attention", "cbam")
DISPLAY_NAMES = {"spatial_attention": "Spatial only", "cbam": "CBAM"}


def parse_args():
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", action="append", default=[], metavar="VARIANT=PATH",
                        help="checkpoint for spatial_attention or cbam; default is the newest run")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--examples", type=int, default=4,
                        help="images per group (both correct, both wrong) in the example figure")
    parser.add_argument("--seed", type=int, default=0, help="seed for picking example images")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    return parser.parse_args()


def collect_with_attention(model, loader, device):
    """Embed every image in a loader and keep its spatial attention map.

    A forward hook on the SpatialAttention module receives the layer4
    features entering the block and recomputes the weights it applies, so
    the model itself is not changed. Returns embeddings, labels and a
    [images, height, width] tensor of attention weights in [0, 1].
    """
    blocks = [module for module in model.modules() if isinstance(module, SpatialAttention)]
    if len(blocks) != 1:
        raise SystemExit(f"Expected one SpatialAttention block, found {len(blocks)}")

    maps = []

    def save_map(module, inputs, output):
        # inputs[0] is the feature map the block reweights
        maps.append(module.attention_map(inputs[0]).squeeze(1).cpu())

    handle = blocks[0].register_forward_hook(save_map)
    try:
        embeddings, labels = collect_embeddings(model, loader, device)
    finally:
        handle.remove()
    return embeddings, labels, torch.cat(maps)


def rank_1_predictions(query_embeddings, gallery_embeddings, gallery_labels):
    """Return the label of the most cosine-similar gallery image for each query."""
    similarities = query_embeddings @ gallery_embeddings.T
    return gallery_labels[similarities.argmax(dim=1)]


def peak_contrast(maps):
    """Per-image difference between the highest and lowest attention weight."""
    flat = maps.flatten(start_dim=1)
    return flat.amax(dim=1) - flat.amin(dim=1)


def map_correlation(first, second):
    """Per-image Pearson correlation between two sets of attention maps."""
    a = first.flatten(start_dim=1)
    b = second.flatten(start_dim=1)
    a = a - a.mean(dim=1, keepdim=True)
    b = b - b.mean(dim=1, keepdim=True)
    return (a * b).sum(dim=1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)


def upsample(attention_map, size=224):
    """Resize a [height, width] map to the displayed image size with bilinear interpolation."""
    return F.interpolate(attention_map[None, None], size=(size, size),
                         mode="bilinear", align_corners=False)[0, 0]


def plot_examples(display_data, indices, groups, results, scales, path):
    """Draw one column per chosen image: the crop, then each model's overlay.

    Each model's overlay uses one colour range for all its panels (the 1st to
    99th percentile of that model's weights over the validation split), so
    panels of the same model can be compared with each other.
    """
    resize = transforms.Resize((224, 224))
    rows = 1 + len(results)
    # sized for the full width of a two-column paper (about 7 in), so text prints at ~6-7 pt
    figure, axes = plt.subplots(rows, len(indices), figsize=(0.95 * len(indices) + 0.6, 1.05 * rows + 0.2))

    for column, (index, group) in enumerate(zip(indices, groups)):
        image, label = display_data[index]
        image = resize(image)
        identity = display_data.rows[index]["identity"]

        axes[0, column].imshow(image)
        axes[0, column].set_title(f"{identity}\n{group}", fontsize=6.5, pad=2)

        for row, (variant, result) in enumerate(results.items(), start=1):
            low, high = scales[variant]
            overlay = upsample(result["maps"][index]).numpy()
            axes[row, column].imshow(image)
            axes[row, column].imshow(overlay, cmap="jet", alpha=0.45, vmin=low, vmax=high)
            # report the raw 7 x 7 range so the colours are not over-read
            weights = result["maps"][index]
            axes[row, column].set_title(
                f"{weights.min():.2f}-{weights.max():.2f}", fontsize=6, pad=2)

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0, 0].set_ylabel("Head crop", fontsize=7)
    # reserve the same colour-bar space on the image row so all rows line up
    spacer = figure.colorbar(matplotlib.cm.ScalarMappable(cmap="jet"),
                             ax=axes[0, :].tolist(), shrink=0.9, pad=0.01)
    spacer.ax.set_visible(False)
    for row, variant in enumerate(results, start=1):
        axes[row, 0].set_ylabel(DISPLAY_NAMES[variant], fontsize=7)
        # each model has its own colour range, so each row gets its own colour bar
        low, high = scales[variant]
        colour_scale = matplotlib.cm.ScalarMappable(
            norm=matplotlib.colors.Normalize(vmin=low, vmax=high), cmap="jet")
        bar = figure.colorbar(colour_scale, ax=axes[row, :].tolist(), shrink=0.9, pad=0.01)
        bar.set_label("weight", fontsize=6)
        bar.ax.tick_params(labelsize=5.5)

    # the paper caption explains the layout, so no figure title here
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_mean_maps(results, path):
    """Draw each model's attention map averaged over all validation queries."""
    # sized for one column of a two-column paper (about 3.3 in wide)
    figure, axes = plt.subplots(1, len(results), figsize=(1.75 * len(results), 1.75))
    for axis, (variant, result) in zip(axes, results.items()):
        mean_map = result["maps"].mean(dim=0)
        shown = axis.imshow(mean_map.numpy(), cmap="viridis")
        low, high = mean_map.min().item(), mean_map.max().item()
        # write each cell's value so the small grid reads exactly
        for y in range(mean_map.size(0)):
            for x in range(mean_map.size(1)):
                # dark text on the bright end of the colour map, white elsewhere
                bright = (mean_map[y, x].item() - low) / max(high - low, 1e-6) > 0.6
                axis.text(x, y, f"{mean_map[y, x]:.2f}", ha="center", va="center",
                          fontsize=4, color="black" if bright else "white")
        axis.set_title(DISPLAY_NAMES[variant], fontsize=7)
        axis.set_xticks([])
        axis.set_yticks([])
        bar = figure.colorbar(shown, ax=axis, shrink=0.8, pad=0.03)
        bar.ax.tick_params(labelsize=5)
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    """Collect attention maps for both models, then write figures and a summary."""
    args = parse_args()
    device = pick_device(args.device)
    checkpoints = {variant: path for variant, path in find_checkpoints(args.checkpoint).items()
                   if variant in SPATIAL_VARIANTS}
    if not checkpoints:
        raise SystemExit("No spatial_attention or cbam checkpoints found")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # same gallery, queries and preprocessing as evaluate.py
    gallery_data = SeaTurtleDataset(split="train", quality_filter=True, transform=IMAGE_TRANSFORM)
    query_data = SeaTurtleDataset(split="valid", quality_filter=True, transform=IMAGE_TRANSFORM)
    display_data = SeaTurtleDataset(split="valid", quality_filter=True)  # untransformed crops
    gallery_loader = DataLoader(gallery_data, batch_size=16, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_data, batch_size=16, shuffle=False, num_workers=0)

    results = {}
    for variant, path in checkpoints.items():
        model, _ = load_model(variant, path, gallery_data.identity_to_label, device)
        gallery_embeddings, gallery_labels = collect_embeddings(model, gallery_loader, device)
        query_embeddings, query_labels, maps = collect_with_attention(model, query_loader, device)
        predictions = rank_1_predictions(query_embeddings, gallery_embeddings, gallery_labels)
        results[variant] = {"maps": maps, "correct": predictions == query_labels}
        print(f"{variant}: rank-1 {results[variant]['correct'].float().mean():.2%}, "
              f"maps {tuple(maps.shape)}")
        del model

    # summary numbers: how peaked the maps are, for correct and missed queries
    summary_rows = []
    for variant, result in results.items():
        contrast = peak_contrast(result["maps"])
        correct = result["correct"]
        summary_rows.append({
            "variant": variant,
            "queries": len(correct),
            "rank_1": correct.float().mean().item(),
            "mean_weight": result["maps"].mean().item(),
            "mean_contrast_all": contrast.mean().item(),
            "mean_contrast_correct": contrast[correct].mean().item(),
            "mean_contrast_wrong": contrast[~correct].mean().item(),
        })

    # how similar the two models' maps are on the same image
    if len(results) == 2:
        correlation = map_correlation(results["spatial_attention"]["maps"], results["cbam"]["maps"])
        for row in summary_rows:
            row["mean_map_correlation_spatial_vs_cbam"] = correlation.mean().item()

    with (args.output_dir / "attention_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    for row in summary_rows:
        print({key: round(value, 4) if isinstance(value, float) else value for key, value in row.items()})

    # pick example images: some every shown model gets right, some every model misses
    all_correct = torch.stack([result["correct"] for result in results.values()]).all(dim=0)
    all_wrong = (~torch.stack([result["correct"] for result in results.values()])).all(dim=0)
    picker = random.Random(args.seed)
    right_indices = picker.sample(all_correct.nonzero().flatten().tolist(), args.examples)
    wrong_indices = picker.sample(all_wrong.nonzero().flatten().tolist(), args.examples)
    indices = right_indices + wrong_indices
    groups = ["matched"] * len(right_indices) + ["missed"] * len(wrong_indices)

    # one colour range per model, shared by all its panels
    scales = {}
    for variant, result in results.items():
        weights = result["maps"].flatten()
        scales[variant] = (weights.quantile(0.01).item(), weights.quantile(0.99).item())

    plot_examples(display_data, indices, groups, results, scales,
                  args.output_dir / "attention_examples.png")
    plot_mean_maps(results, args.output_dir / "attention_mean.png")
    print(f"Wrote figures and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
