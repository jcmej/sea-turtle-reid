# sea-turtle-reid

Sea turtle re-identification using ResNet-50, ArcFace, and attention mechanisms.

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

Downloads [SeaTurtleID2022](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022)
(version 4) into `data/raw/SeaTurtleID2022/`. Data is excluded from Git.

## Load images

```python
from dataset import SeaTurtleDataset

train = SeaTurtleDataset(split="train")
valid = SeaTurtleDataset(split="valid")
test = SeaTurtleDataset(split="test")

image, label = train[0]  # Full RGB PIL image and integer identity label
```

The loader reads the original `metadata_splits.csv` and uses its time-aware
`split_closed` partitions: 4,679 train, 1,418 validation, and 2,632 test images.
All evaluation identities occur in training. Identity labels are consistent
across splits. Pass a `transform` callable to preprocess images.
