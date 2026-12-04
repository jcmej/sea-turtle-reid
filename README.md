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

## Project notebooks

- `data_quality_review.ipynb`: original data, head crops, clarity, and sharpness exploration.
- `baseline_channel_attention.ipynb`: model inputs and training for all four variants (baseline, channel attention, spatial attention, CBAM).
- `models.py` and `evaluate.py`: model definitions and the shared checkpoint evaluation.
- `visualize_attention.py`: spatial attention figures for the spatial-only and CBAM models.
- `plot_training_curves.py`: per-epoch validation rank-1 and training loss for all four runs.
- `plot_dataset_examples.py`: example head crops across years for the report.
- [Data quality notes](data_quality_notes.md): decisions, subset counts, and limitations.

## Evaluate checkpoints

Training in the notebook writes `runs/<variant>/<timestamp>/best_model.pt` for
`baseline`, `channel_attention`, `spatial_attention`, and `cbam`. `evaluate.py`
rebuilds each model from `models.py`, embeds the filtered training split as the
gallery, and reports rank-1, rank-5, mAP, rank-1 by clarity and by training
images per turtle, parameter counts, and inference time:

```sh
python evaluate.py --split valid               # rank-1 should match the notebook
python evaluate.py --split test --device mps   # final shared evaluation
```

It uses the newest run of each variant unless `--checkpoint VARIANT=PATH` is
given, and writes a CSV under `runs/evaluation/`. Measure timing for all four
models on one idle machine so the comparison is fair.

## Visualize spatial attention

`visualize_attention.py` records the 7 × 7 spatial attention map from the
`spatial_attention` and `cbam` checkpoints for every validation query and
writes to `figures/`:

- `attention_examples.png`: head crops with each model's map overlaid, for
  queries both models match and queries both miss at rank-1
- `attention_mean.png`: each model's map averaged over the validation split
- `attention_summary.csv`: how peaked the maps are for matched and missed
  queries, and how similar the two models' maps are

```sh
python visualize_attention.py
```

The channel attention block has no spatial map, so it is not shown.

## Plot dataset examples

`plot_dataset_examples.py` writes `figures/dataset_examples.png`: head crops of
the four turtles whose training photographs span the most years, three from
training and one from validation each, labelled with year and clarity.

```sh
python plot_dataset_examples.py
```

## Plot training curves

`plot_training_curves.py` reads the newest `runs/<variant>/*/metrics.csv` for
each variant and writes `figures/training_curves.png` (validation rank-1 and
training loss per epoch, saved checkpoint circled) and
`figures/training_summary.csv` (best and final scores per variant):

```sh
python plot_training_curves.py
```

For the shared experiment subset, use `SeaTurtleDataset(split="train", quality_filter=True)`
(and the same flag for `valid` and `test`). This keeps clarity 1–3 images with head
boxes, ensures evaluation identities occur in filtered training, and returns head
crops. Labels are consistent across filtered splits. With the flag omitted, the
loader keeps its original full-image behavior. Run both notebooks from the repo root.
