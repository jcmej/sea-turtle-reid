# ResNet-50 baseline results

The five-epoch run reached **31.5% validation rank-1** with ImageNet-pretrained ResNet-50 fine-tuned using ArcFace and a learned 128-dimensional embedding. A frozen ImageNet ResNet-50 using its 2,048 pooled features scored **8.8%**, a difference of **22.7 percentage points**.

Both used the same clarity-filtered head crops, 3,728 reference images from the training split, and 1,193 validation queries. Rank-1 used the label of the closest reference image by cosine similarity. These are validation results from one run on the filtered subset. The comparison measures the whole fine-tuning pipeline against pretrained features, and attention was absent from both models.

| Epoch | Average training loss | Validation rank-1 |
| ---: | ---: | ---: |
| 1 | 39.767 | 8.7% |
| 2 | 35.137 | 15.3% |
| 3 | 28.283 | 25.8% |
| 4 | 17.248 | 29.8% |
| 5 | 8.288 | 31.5% |

The original run saved scores in the notebook output. Checkpoint files and CSV logs are written by the updated training cell.
