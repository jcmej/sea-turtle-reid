"""Load original SeaTurtleID2022 images or the filtered head-crop subset."""

import csv
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent


class SeaTurtleDataset:
    """Return (RGB PIL image, integer identity label), optionally transformed.

    quality_filter=True selects clarity 1–3 images with head boxes, removes
    evaluation identities absent from filtered training, and returns head crops.
    The default keeps the original full-image dataset for exploration.
    """

    def __init__(self, split=None, transform=None, data_dir=ROOT / "data",
                 quality_filter=False):
        """Load split metadata and, if requested, apply the quality filter."""
        self.image_dir = Path(data_dir) / "raw/SeaTurtleID2022/turtles-data/data"
        self.transform = transform
        self.quality_filter = quality_filter
        self.head_boxes = {}

        with (self.image_dir / "metadata_splits.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))

        available = {row["split_closed"] for row in rows}
        if split is not None and split not in available:
            raise ValueError(f"Unknown split {split!r}. Choose from {sorted(available)}")

        if quality_filter:
            with (self.image_dir / "annotations.json").open() as file:
                annotations = json.load(file)
            for category in annotations["categories"]:
                if category["name"] == "head":
                    head_category_id = category["id"]
            for annotation in annotations["annotations"]:
                if annotation["category_id"] == head_category_id:
                    self.head_boxes[annotation["image_id"]] = annotation["bbox"]

            eligible_rows = []
            for row in rows:
                has_head = int(row["id"]) in self.head_boxes
                if has_head and int(row["clarity"]) <= 3:
                    eligible_rows.append(row)

            training_identities = set()
            for row in eligible_rows:
                if row["split_closed"] == "train":
                    training_identities.add(row["identity"])

            rows = []
            for row in eligible_rows:
                if row["identity"] in training_identities:
                    rows.append(row)

        # Build labels before selecting a split so every split uses the same map.
        identities = sorted({row["identity"] for row in rows})
        self.identity_to_label = {}
        for label, identity in enumerate(identities):
            self.identity_to_label[identity] = label
        self.rows = [row for row in rows if split is None or row["split_closed"] == split]

    def __len__(self):
        """Return the number of images in this split."""
        return len(self.rows)

    def __getitem__(self, index):
        """Return the (head-cropped) RGB image and its identity label."""
        row = self.rows[index]
        with Image.open(self.image_dir / row["file_name"]) as source:
            image = source.convert("RGB")
        if self.quality_filter:
            x, y, width, height = self.head_boxes[int(row["id"])]
            image = image.crop((x, y, x + width, y + height))
        if self.transform is not None:
            image = self.transform(image)
        return image, self.identity_to_label[row["identity"]]
