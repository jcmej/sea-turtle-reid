# Sea turtle re-identification

This project compares four ImageNet-pretrained ResNet-50 variants trained with ArcFace: baseline, channel attention, spatial attention, and CBAM. All use the same quality-filtered, time-aware splits of SeaTurtleID2022.

## Setup

Run commands from this folder. We used Python 3.13, PyTorch, TorchVision, PyTorch Metric Learning, Pillow, Matplotlib, NumPy, and OpenCV. The dataset download script requires curl and internet access.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
~~~

The downloader installs SeaTurtleID2022 version 4 under `data/raw/SeaTurtleID2022/`. The download is about 1.76 GB. The dataset loader uses the official split assignments, keeps images with annotated head boxes and clarity levels 1–3, and keeps evaluation queries only when their identity appears in filtered training. It yields 3,728 training crops, 1,193 validation crops, and 2,134 test crops.

## Train and test

~~~sh
python -u train.py
python -u evaluate.py --split test
~~~

`train.py` trains baseline, channel attention, spatial attention, and CBAM in order, for 10 epochs apiece. Training selects CUDA, Apple MPS, or CPU based on availability. The first training run downloads the ImageNet weights if needed. Each variant saves its best validation checkpoint and per-epoch metrics in `runs/<variant>/<timestamp>/`.

`evaluate.py` uses the newest checkpoint for each variant unless overridden with `--checkpoint VARIANT=PATH`. For the full comparison, check that all four checkpoints are present. The evaluator uses the training gallery and held-out test queries to measure rank-1, rank-5, mAP, subgroup accuracy, parameter counts, and inference time. It writes a CSV under `runs/evaluation/`. Pass `--device mps` to explicitly select the Apple GPU, `--split valid` for a validation check, or `--skip-timing` to omit inference timing.

## Optional analysis

~~~sh
python data_quality_review.py
python plot_dataset_examples.py
python plot_training_curves.py
python visualize_attention.py
~~~

`data_quality_review.py` displays Matplotlib figures and prints dataset and crop-quality summaries. Close each figure window to advance. The other scripts write figures under `figures/`. Training curves require the metrics CSVs, and attention visualizations require the spatial and CBAM checkpoints.

## Sources

- [SeaTurtleID2022 v4](https://www.kaggle.com/datasets/wildlifedatasets/seaturtleid2022) for the dataset and annotations.
- [TorchVision ResNet-50](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html) for the pretrained backbone.
- [PyTorch Metric Learning ArcFace](https://kevinmusgrave.github.io/pytorch-metric-learning/losses/arcface_loss/) for the training loss.
- [CBAM](https://arxiv.org/abs/1807.06521) for the attention design. We applied the attention blocks once after ResNet's last convolutional stage.
