# Data quality decisions

This is a computer vision course project comparing ResNet-50 + ArcFace with spatial attention, channel attention, and CBAM. Keep data preparation identical across all four models. Baseline and channel attention are our initial implementation; the teammate owns spatial attention and CBAM.

## What we observed

- Full-scene resizing can make facial scale patterns too small. Use supplied head boxes to crop before model preprocessing.
- `annotations.json` links regions to CSV image IDs. Head boxes are `[x, y, width, height]`; Pillow takes `(left, top, right, bottom)`. Other region categories are turtle and flipper. Masks and orientation attributes are also available.
- Native crop resolution matters: the inspected t128 head is only 50 × 35 pixels. Enlarging it cannot restore missing detail. Some small crops, such as t092, still show scale patterns.
- Variance of the Laplacian flags weak edges and blur. It is not an identification probability or a reliable overall quality ranking: tiny, pixelated or noisy crops can score highly. No sharpness threshold is used for filtering.
- Expert clarity runs from 1 (best) to 4 (worst), judging visibility of identifying details rather than head orientation. Levels 2 and 3 are intermediate; we have not found precise numeric cutoffs. [Definition, Section 2.2](https://arxiv.org/html/2603.04163v2#S2.SS2). That paper describes a 7,582-head subset, so its counts differ from this archive.
- Local clarity counts across 8,729 images: 1 = 1,641; 2 = 2,582; 3 = 2,883; 4 = 1,623.
- 203 images lack a head annotation: train 108, valid 38, test 57. Of these, 202 have clarity 4 and one has clarity 3. Missing annotations alone do not establish whether the head is invisible or simply unannotated.

## Selected rule

1. Keep only images with a head box and clarity 1, 2, or 3.
2. Determine eligible identities from the remaining training images.
3. Keep validation/test images only if their identity remains in training.
4. Preserve every image's original `split_closed` assignment. Never move evaluation images into training.
5. Return head crops and use a shared contiguous label map built across this subset before selecting individual splits.

Keeping only clarity 1–2 would leave 2,066 training images and 311 identities. Keeping 1–3 preserves 3,728 training images and 416 identities. The latter still requires removing evaluation images for two validation identities and eight test identities absent from filtered training. Training identities do not all need evaluation images for the setup to be closed-set.

## Final subset

| Split | Images | Identities |
| --- | ---: | ---: |
| train | 3,728 | 416 |
| valid | 1,193 | 155 |
| test | 2,134 | 254 |

These are results on a quality-filtered subset of SeaTurtleID2022, not the complete official benchmark. Filtering changes difficulty and identity coverage; report the rule and counts with the ablation results. Head locations are supplied annotations, so this experiment evaluates identification from annotated crops rather than automatic head detection. The rule was chosen during training-image exploration; no test model results were used to tune it.

## Files and next step

- `data_quality_review.ipynb`: original-data exploration, sharpness diagnostics, missing-head metadata, and clarity examples. Its preserved outputs describe the original data.
- `baseline_channel_attention.ipynb`: filtered split inspection and batch preparation, followed by the baseline/model work.
- `dataset.py`: default loads original full images; `quality_filter=True` selects the shared subset and returns head crops. Original files remain untouched.

The current batch transform uses square resizing to 224 × 224 and ImageNet normalization. Square resizing can distort head proportions; aspect-preserving resize/padding is a possible next refinement before fixing the training configuration. Implement the baseline and ArcFace next, with the same final preprocessing and evaluation across the four models.
