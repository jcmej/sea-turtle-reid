"""Inspect head crops and clarity ratings."""

import random
import matplotlib.pyplot as plt
from dataset import SeaTurtleDataset

random.seed(42)


# Inspect dataset splits


train_data = SeaTurtleDataset(split="train")
validation_data = SeaTurtleDataset(split="valid")
test_data = SeaTurtleDataset(split="test")

def describe_split(name, dataset):
    """Print image and identity counts for one split."""
    unique_identities = set()
    for row in dataset.rows:
        turtle_identity = row['identity']
        unique_identities.add(turtle_identity)

    image_count = len(dataset)
    identity_count = len(unique_identities)

    print(f'{name}: {image_count} images, {identity_count} identities')

describe_split('train', train_data)
describe_split('valid', validation_data)
describe_split('test', test_data)

print(f'\nExample metadata:')
print(train_data.rows[0])


# View original images


indices = random.sample(range(len(train_data)), 4)
fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, index in zip(axes, indices):
    image, label = train_data[index]
    row = train_data.rows[index]
    ax.imshow(image)
    ax.set_title(f"{row['identity']} | label {label}")
    ax.axis('off')

plt.tight_layout()
plt.show()


# Inspect head crops


import json
from pathlib import Path
from PIL import Image

image_directory = Path("data/raw/SeaTurtleID2022/turtles-data/data")

with open(image_directory / "annotations.json") as file:
    annotations = json.load(file)

for category in annotations["categories"]:
    if category["name"] == "head":
        head_category_id = category["id"]

head_boxes = {}
for annotation in annotations["annotations"]:
    if annotation["category_id"] == head_category_id:
        head_boxes[annotation["image_id"]] = annotation["bbox"]

# include t128 and two sampled training images
sample_indices = []
for index, row in enumerate(train_data.rows):
    if row["identity"] == "t128":
        sample_indices.append(index)
        break

for index in indices:
    if train_data.rows[index]["identity"] != "t128":
        sample_indices.append(index)
    if len(sample_indices) == 3:
        break

fig, axes = plt.subplots(len(sample_indices), 3, figsize=(12, 4 * len(sample_indices)))

for plot_row, index in enumerate(sample_indices):
    row = train_data.rows[index]
    image_id = int(row["id"])

    with Image.open(image_directory / row["file_name"]) as source_image:
        image = source_image.convert("RGB")

    axes[plot_row, 0].imshow(image)
    axes[plot_row, 0].set_title(f"{row['identity']} | original {image.width} x {image.height}")

    if image_id in head_boxes:
        # convert box dimensions to crop corners
        x, y, width, height = head_boxes[image_id]
        head = image.crop((x, y, x + width, y + height))
        resized_head = head.resize((224, 224), Image.Resampling.BILINEAR)

        axes[plot_row, 1].imshow(head)
        axes[plot_row, 1].set_title(f"Head crop: {head.width} x {head.height}")
        axes[plot_row, 2].imshow(resized_head)
        axes[plot_row, 2].set_title("Head resized to 224 x 224")
    else:
        axes[plot_row, 1].set_title("No head annotation")
        axes[plot_row, 2].set_title("No head annotation")

    for ax in axes[plot_row]:
        ax.axis("off")

plt.tight_layout()
plt.show()


# Review head-crop quality


import cv2
import numpy as np


def describe_head_quality(head_crop):
    """Return the size and Laplacian sharpness of one head crop."""
    grayscale = np.array(head_crop.convert("L"))
    edge_response = cv2.Laplacian(grayscale, cv2.CV_64F)

    return {
        "width": head_crop.width,
        "height": head_crop.height,
        "sharpness": float(edge_response.var()),
    }


# measure sharpness before resizing
quality_records = []
missing_heads = 0

for row in train_data.rows:
    image_id = int(row["id"])
    if image_id not in head_boxes:
        missing_heads += 1
        continue

    x, y, width, height = head_boxes[image_id]
    with Image.open(image_directory / row["file_name"]) as original:
        head = original.convert("RGB").crop((x, y, x + width, y + height))

    quality = describe_head_quality(head)
    quality["identity"] = row["identity"]
    quality["file_name"] = row["file_name"]
    quality["image_id"] = image_id
    quality_records.append(quality)

# sort by sharpness
def get_sharpness(record):
    """Sort key: the sharpness score of a quality record."""
    return record["sharpness"]


quality_records.sort(key=get_sharpness)
print(f"Scored {len(quality_records)} training head crops.")
print(f"Images without a head annotation: {missing_heads}")

# show three crops from each score range
group_names = ["Lowest scores", "Middle scores", "Highest scores"]
group_starts = [0, len(quality_records) // 2 - 1, len(quality_records) - 3]
fig, axes = plt.subplots(3, 3, figsize=(12, 10))

for plot_row in range(3):
    start = group_starts[plot_row]
    for plot_column in range(3):
        record = quality_records[start + plot_column]
        x, y, width, height = head_boxes[record["image_id"]]

        with Image.open(image_directory / record["file_name"]) as original:
            head = original.convert("RGB").crop((x, y, x + width, y + height))

        ax = axes[plot_row, plot_column]
        ax.imshow(head)
        ax.set_title(
            f"{group_names[plot_row]} | {record['identity']}\n"
            f"{record['width']} x {record['height']} | sharpness {record['sharpness']:.1f}"
        )
        ax.axis("off")

plt.tight_layout()
plt.show()


# Check missing head annotations


from pprint import pprint

# group missing head annotations by split
missing_head_samples = {}

for split_name, split_data in [
    ("train", train_data),
    ("valid", validation_data),
    ("test", test_data),
]:
    missing_samples = []
    for row in split_data.rows:
        image_id = int(row["id"])
        if image_id not in head_boxes:
            missing_samples.append(row.copy())

    missing_head_samples[split_name] = missing_samples
    annotated_count = len(split_data) - len(missing_samples)
    print(f"{split_name}: {annotated_count} with head boxes, {len(missing_samples)} without")

# set to None to print all missing samples
metadata_limit = 5

for split_name in missing_head_samples:
    missing_samples = missing_head_samples[split_name]
    print(f"\n{split_name}: missing head annotation metadata")
    for row in missing_samples[:metadata_limit]:
        pprint(row, sort_dicts=False)
        print()

    if metadata_limit is not None and len(missing_samples) > metadata_limit:
        print(f"Showing {metadata_limit} of {len(missing_samples)}. "
              f"All records are in missing_head_samples['{split_name}'].")


# Compare expert clarity with sharpness


# group training crops by clarity
clarity_groups = {1: [], 2: [], 3: [], 4: []}
missing_by_clarity = {1: 0, 2: 0, 3: 0, 4: 0}

for row in train_data.rows:
    clarity = int(row["clarity"])
    image_id = int(row["id"])
    if image_id in head_boxes:
        clarity_groups[clarity].append(row)
    else:
        missing_by_clarity[clarity] += 1

# use a separate seed for the sample preview
sample_generator = random.Random(42)
fig, axes = plt.subplots(4, 3, figsize=(12, 14))

for clarity in range(1, 5):
    candidates = clarity_groups[clarity]
    sample_count = min(3, len(candidates))
    samples = sample_generator.sample(candidates, sample_count)
    print(f"Clarity {clarity}: {len(candidates)} with head boxes, "
          f"{missing_by_clarity[clarity]} without")

    for column in range(3):
        ax = axes[clarity - 1, column]
        ax.axis("off")
        if column >= sample_count:
            ax.set_title(f"Clarity {clarity}: no additional annotated sample")
            continue

        row = samples[column]
        image_id = int(row["id"])
        x, y, width, height = head_boxes[image_id]

        with Image.open(image_directory / row["file_name"]) as original:
            head = original.convert("RGB").crop((x, y, x + width, y + height))

        quality = describe_head_quality(head)
        ax.imshow(head)
        ax.set_title(
            f"Clarity {clarity} | {row['identity']}\n"
            f"{head.width} x {head.height} | sharpness {quality['sharpness']:.1f}"
        )

plt.tight_layout()
plt.show()
