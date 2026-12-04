"""Evaluate the four ablation checkpoints with one shared protocol.

For each variant this script loads best_model.pt, embeds the filtered training
split as the gallery, embeds a query split, and reports:
  - rank-1 and rank-5 accuracy (CMC): the query identity appears among the
    k most cosine-similar gallery images
  - mAP: mean average precision of the gallery ranking per query
  - rank-1 split by query clarity (1-3) and by whether the turtle has at
    most five training images
  - total parameters and parameters added by attention
  - inference time per image at batch size 1 and 16 (optional)

Rank-1 on --split valid reproduces the notebook's validation score, which is a
quick check that a checkpoint loaded correctly. Use --split test only for the
final shared evaluation the team agreed on.

Examples (run from the repo root):
  python evaluate.py --split valid
  python evaluate.py --split test --device mps
  python evaluate.py --checkpoint cbam=runs/cbam/<run>/best_model.pt --skip-timing
"""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import SeaTurtleDataset
from models import VARIANTS, attention_parameter_count, build_encoder

ROOT = Path(__file__).resolve().parent

# same preprocessing as the notebook: square resize and ImageNet normalization
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def parse_args():
    """Read command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=("valid", "test"), default="valid",
                        help="query split; the gallery is always the training split")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="VARIANT=PATH",
                        help="checkpoint for one variant; repeatable. Without it the newest "
                             "runs/<variant>/*/best_model.pt is used for every variant found")
    parser.add_argument("--device", default=None,
                        help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--skip-timing", action="store_true",
                        help="skip the inference-time measurement")
    parser.add_argument("--output", type=Path, default=None,
                        help="CSV path (default: runs/evaluation/<split>_<time>.csv)")
    return parser.parse_args()


def pick_device(name):
    """Return the requested torch device, or the best one available."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_checkpoints(overrides):
    """Map each variant to a checkpoint path.

    Explicit VARIANT=PATH options win. Otherwise take the newest run folder
    under runs/<variant>/ that contains best_model.pt. Variants without a
    checkpoint are skipped with a message.
    """
    chosen = {}
    for item in overrides:
        variant, _, path = item.partition("=")
        if variant not in VARIANTS or not path:
            raise SystemExit(f"--checkpoint expects VARIANT=PATH with VARIANT in {VARIANTS}")
        chosen[variant] = Path(path)

    for variant in VARIANTS:
        if variant in chosen:
            continue
        # run folder names are timestamps, so sorting puts the newest last
        candidates = sorted((ROOT / "runs" / variant).glob("*/best_model.pt"))
        if candidates:
            chosen[variant] = candidates[-1]
        else:
            print(f"Skipping {variant}: no runs/{variant}/*/best_model.pt")
    return {variant: chosen[variant] for variant in VARIANTS if variant in chosen}


def load_model(variant, path, identity_to_label, device):
    """Rebuild a variant, load its weights strictly, and check its metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    if checkpoint["variant"] != variant:
        raise SystemExit(f"{path} holds {checkpoint['variant']!r}, not {variant!r}")
    # a different label map would mean a different data subset was used
    if checkpoint["identity_to_label"] != identity_to_label:
        raise SystemExit(f"{path} was trained with a different identity label map")

    model = build_encoder(variant)
    # strict loading fails if the architecture does not match the checkpoint
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


@torch.inference_mode()
def collect_embeddings(model, loader, device):
    """Return L2-normalized embeddings and labels for every image in a loader."""
    embedding_batches, label_batches = [], []
    for images, labels in loader:
        embeddings = F.normalize(model(images.to(device)), dim=1)
        embedding_batches.append(embeddings.cpu())
        label_batches.append(labels)
    return torch.cat(embedding_batches), torch.cat(label_batches)


def retrieval_metrics(query_embeddings, query_labels, gallery_embeddings, gallery_labels):
    """Compute rank-1, rank-5 and mAP for cosine-similarity retrieval.

    Rank-k counts a query as correct when any of its k most similar gallery
    images has the query's identity. Average precision is the mean of the
    precision at each correct gallery position in the full ranking.
    """
    similarities = query_embeddings @ gallery_embeddings.T
    order = similarities.argsort(dim=1, descending=True)

    # matches[i, j] is True when the j-th ranked gallery image shares query i's identity
    matches = gallery_labels[order] == query_labels[:, None]

    rank_1 = matches[:, :1].any(dim=1).float().mean().item()
    rank_5 = matches[:, :5].any(dim=1).float().mean().item()

    # precision at every position, kept only where the ranked image is correct
    hits = matches.float()
    cumulative_hits = hits.cumsum(dim=1)
    positions = torch.arange(1, hits.size(1) + 1, dtype=torch.float32)
    precision_at_hits = (cumulative_hits / positions) * hits
    # closed set: every query identity has at least one gallery image
    average_precision = precision_at_hits.sum(dim=1) / hits.sum(dim=1)

    return {"rank_1": rank_1, "rank_5": rank_5, "mAP": average_precision.mean().item()}


def rank_1_breakdown(query_embeddings, query_labels, gallery_embeddings, gallery_labels,
                     query_rows, few_shot_limit=5):
    """Split rank-1 accuracy by image clarity and by training images per identity.

    Clarity is the expert rating of each query (1 best, 3 worst after filtering).
    "Few-shot" queries belong to identities with at most few_shot_limit gallery
    (training) images; the median identity has six. Returns fractions keyed by
    group, plus the number of queries in each group.
    """
    similarities = query_embeddings @ gallery_embeddings.T
    correct = gallery_labels[similarities.argmax(dim=1)] == query_labels

    # training images available for each identity label
    gallery_counts = torch.bincount(gallery_labels, minlength=int(query_labels.max()) + 1)
    few_shot = gallery_counts[query_labels] <= few_shot_limit
    clarity = torch.tensor([int(row["clarity"]) for row in query_rows])

    groups = {f"clarity_{level}": clarity == level for level in (1, 2, 3)}
    groups[f"le_{few_shot_limit}_train_images"] = few_shot
    groups[f"gt_{few_shot_limit}_train_images"] = ~few_shot

    breakdown = {}
    for name, mask in groups.items():
        breakdown[f"rank_1_{name}"] = correct[mask].float().mean().item()
        breakdown[f"queries_{name}"] = int(mask.sum())
    return breakdown


def synchronize(device):
    """Wait for queued GPU work so timings measure completed computation."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def time_inference(model, device, batch_size, warmup=10, repeats=50):
    """Return median milliseconds per image for a forward pass at one batch size."""
    images = torch.randn(batch_size, 3, 224, 224, device=device)

    # warm-up passes let the backend allocate memory and pick kernels
    for _ in range(warmup):
        model(images)
    synchronize(device)

    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        model(images)
        synchronize(device)
        durations.append(time.perf_counter() - start)

    durations.sort()
    median_seconds = durations[len(durations) // 2]
    return 1000 * median_seconds / batch_size


def main():
    """Evaluate every available variant and write one CSV row per variant."""
    args = parse_args()
    device = pick_device(args.device)
    checkpoints = find_checkpoints(args.checkpoint)
    if not checkpoints:
        raise SystemExit("No checkpoints found")

    # gallery is the filtered training split, queries are the chosen split
    gallery_data = SeaTurtleDataset(split="train", quality_filter=True,
                                    transform=IMAGE_TRANSFORM)
    query_data = SeaTurtleDataset(split=args.split, quality_filter=True,
                                  transform=IMAGE_TRANSFORM)
    gallery_loader = DataLoader(gallery_data, batch_size=16, shuffle=False, num_workers=0)
    query_loader = DataLoader(query_data, batch_size=16, shuffle=False, num_workers=0)
    print(f"Device {device} | gallery {len(gallery_data)} train images | "
          f"queries {len(query_data)} {args.split} images")

    rows = []
    for variant, path in checkpoints.items():
        model, checkpoint = load_model(variant, path, gallery_data.identity_to_label, device)

        gallery_embeddings, gallery_labels = collect_embeddings(model, gallery_loader, device)
        query_embeddings, query_labels = collect_embeddings(model, query_loader, device)
        metrics = retrieval_metrics(query_embeddings, query_labels,
                                    gallery_embeddings, gallery_labels)
        # where the errors are: by image clarity and by training images per turtle
        breakdown = rank_1_breakdown(query_embeddings, query_labels, gallery_embeddings,
                                     gallery_labels, query_data.rows)

        row = {
            "variant": variant,
            "split": args.split,
            "checkpoint": str(path),
            "best_epoch": checkpoint["epoch"],
            "saved_validation_rank_1": checkpoint["validation_rank_1"],
            **metrics,
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "attention_parameters": attention_parameter_count(model),
            **breakdown,
        }
        if not args.skip_timing:
            row["ms_per_image_batch_1"] = time_inference(model, device, batch_size=1)
            row["ms_per_image_batch_16"] = time_inference(model, device, batch_size=16)
        rows.append(row)

        timing = ""
        if not args.skip_timing:
            timing = (f" | {row['ms_per_image_batch_1']:.2f} ms/img (b1)"
                      f" {row['ms_per_image_batch_16']:.2f} ms/img (b16)")
        print(f"{variant:18} rank-1 {metrics['rank_1']:.2%} | rank-5 {metrics['rank_5']:.2%} "
              f"| mAP {metrics['mAP']:.2%} | +{row['attention_parameters']:,} params{timing}")
        print(" " * 19 + "rank-1 by clarity 1/2/3: "
              + " / ".join(f"{breakdown[f'rank_1_clarity_{c}']:.2%}" for c in (1, 2, 3))
              + f" | <=5 train imgs {breakdown['rank_1_le_5_train_images']:.2%}"
              + f" | >5 {breakdown['rank_1_gt_5_train_images']:.2%}")

        # free GPU memory before loading the next model
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    output = args.output or ROOT / "runs" / "evaluation" / (
        f"{args.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
