"""Load SeaTurtleID2022 images using its original metadata and splits."""

import csv
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent


class SeaTurtleDataset:
    """Return (RGB PIL image, integer identity label), optionally transformed."""

    def __init__(self, split=None, transform=None, data_dir=ROOT / "data"):
        self.image_dir = Path(data_dir) / "raw/SeaTurtleID2022/turtles-data/data"
        self.transform = transform
        with (self.image_dir / "metadata_splits.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        available = {row["split_closed"] for row in rows}
        if split is not None and split not in available:
            raise ValueError(f"Unknown split {split!r}; choose from {sorted(available)}")
        self.rows = [row for row in rows if split is None or row["split_closed"] == split]
        self.identity_to_label = {
            identity: label
            for label, identity in enumerate(sorted({row["identity"] for row in rows}))
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.image_dir / row["file_name"]) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.identity_to_label[row["identity"]]
