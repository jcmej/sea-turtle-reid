# Sea turtle re-identification

Can attention help a model tell individual sea turtles apart from photographs of their heads? In this computer vision course project, we fine-tuned ResNet-50 with ArcFace and compared a baseline with channel attention, spatial attention, and CBAM.

**The baseline and channel attention tied at 19.73% test rank-1.** The baseline ranked correct matches higher overall, with the best mean average precision (mAP). Spatial attention and CBAM scored lower across the three retrieval metrics.

## Held-out results

| Model | Rank-1 | Rank-5 | mAP | Added parameters | Inference ms/image (batch 1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | **19.73%** | 25.35% | **18.56%** | 0 | 7.65 |
| Channel attention | **19.73%** | **25.77%** | 17.89% | 524,288 | 7.74 |
| Spatial attention | 18.46% | 23.06% | 17.09% | 98 | 7.76 |
| CBAM | 16.73% | 22.12% | 15.97% | 524,386 | 7.89 |

Rank-1 is the percentage of queries whose closest gallery match is the right turtle. Rank-5 counts a correct identity anywhere in the first five matches. Inference times were measured on the same MacBook Pro using PyTorch MPS. The [full results CSV](results/test_metrics.csv) includes the best validation epoch, total parameter counts, batch-16 timings, and subgroup results with query counts.

- Baseline rank-1 fell from **33.45%** on clarity-1 queries to **9.75%** on clarity-3 queries.
- Baseline rank-1 was **2.88%** for turtles with at most five training photos and **25.65%** for turtles with more than five. All four variants showed a similar gap.
- These results come from one run per model on a filtered subset. The subgroup differences are descriptive and may reflect multiple factors, including image clarity and camera angle.

![Validation rank-1 and training loss over ten epochs for the four models](docs/assets/training_curves.png)

Circles mark the checkpoints selected on validation. The table above evaluates those checkpoints on the held-out test set.

## Method

We used [SeaTurtleID2022 v4](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022). We kept annotated head crops with expert clarity ratings of 1–3, preserved the original time-aware splits, and kept evaluation identities only if they still had a training crop. That yielded **3,728 training crops, 1,193 validation crops, and 2,134 test crops**. See [data quality notes](docs/data_quality_notes.md) for the filter and split counts.

All variants use the same 224 × 224 preprocessing, ImageNet-pretrained backbone, 128-dimensional embedding, and ArcFace loss. The attention variants insert their blocks once, after ResNet's final convolutional stage and before global pooling. Each model trains for ten epochs, and its best validation checkpoint is used to rank test queries by cosine similarity against the same training gallery.

## Run locally

From the repo root, set up the environment and download the dataset:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
```

`train.py` trains all four variants for 10 epochs each. It uses CUDA, MPS, or CPU based on availability and downloads the pretrained ImageNet weights on the first run if needed. Each run writes a checkpoint and an epoch CSV under `runs/<variant>/<timestamp>/`. For an interactive workflow, use [baseline_channel_attention.ipynb](baseline_channel_attention.ipynb).

```sh
python -u train.py
python -u evaluate.py --split test
python -m scripts.plot_training_curves
```

The evaluator takes the newest checkpoint per variant unless given `--checkpoint VARIANT=PATH`. Use `--split valid` to check validation results or `--device mps` to select the Apple GPU. It writes a CSV under `runs/evaluation/`.

[data_quality_review.ipynb](data_quality_review.ipynb) explores crop quality and missing annotations. See the [head crop examples](figures/dataset_examples.png) and [spatial attention overlays](figures/attention_examples.png). To review the data or regenerate the figures locally:

```sh
python data_quality_review.py
python -m scripts.plot_dataset_examples
python -m scripts.visualize_attention
```

## Photo credit

**All SeaTurtleID2022 photographs are copyright © 2022 Kostas Papafitsoros, their sole copyright owner.** This includes the photographs shown in the figures and notebook outputs. The repository's code license does not cover the photographs.

## Contributions and sources

I built the dataset loader and quality filter, implemented and trained the baseline and channel-attention variants, set up the shared training loop and checkpoint logging, and ran the final four-model evaluation. My teammate Alvaro Canseco-Martinez implemented and trained spatial attention and CBAM and wrote the shared evaluation and attention visualization code.

The project uses [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) and [PyTorch Metric Learning's ArcFace loss](https://kevinmusgrave.github.io/pytorch-metric-learning/losses/arcface_loss/). The attention blocks follow the [CBAM paper](https://arxiv.org/abs/1807.06521).
