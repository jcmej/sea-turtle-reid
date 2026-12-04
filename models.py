"""Model definitions shared by the evaluation script.

These mirror the cells in baseline_channel_attention.ipynb so saved checkpoints
can be rebuilt outside the notebook. The attention blocks follow CBAM
(Woo et al., 2018, https://arxiv.org/abs/1807.06521, section 3.1). Each block
is attached once, after ResNet-50 layer4 and before global average pooling,
rather than inside every residual block as in the paper.
"""

import torch
from torch import nn
from torchvision.models import resnet50

EMBEDDING_SIZE = 128
VARIANTS = ("baseline", "channel_attention", "spatial_attention", "cbam")


class ChannelAttention(nn.Module):
    """CBAM channel attention: one weight in [0, 1] per channel.

    Average- and max-pooled channel descriptors pass through a shared two-layer
    MLP (1x1 convolutions), are summed, and go through a sigmoid. The weight is
    applied across that channel's whole grid. Same as the notebook cell.
    """

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden_channels = channels // reduction

        # squeeze the channels then bring them back to their original count
        self.shared = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
        )

    def forward(self, features):
        """Reweight each channel of a [batch, channels, height, width] feature map."""
        # collapse height and width but keep both axes for broadcasting
        average = features.mean(dim=(2, 3), keepdim=True)
        maximum = features.amax(dim=(2, 3), keepdim=True)

        # use the same network for both summaries
        scores = self.shared(average) + self.shared(maximum)
        weights = torch.sigmoid(scores)

        # use one weight across every location in its channel
        return features * weights


class SpatialAttention(nn.Module):
    """CBAM spatial attention: one weight in [0, 1] per grid location.

    Channel-wise average and max maps are stacked and passed through a 7x7
    convolution and a sigmoid. The weight is applied across every channel at
    that location. Same as the notebook cell.
    """

    def __init__(self, kernel_size=7):
        super().__init__()

        # two input maps (channel average and channel max) become one weight map
        # padding keeps the height and width unchanged
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )

    def attention_map(self, features):
        """Return the [batch, 1, height, width] weights without applying them."""
        # summarize every location across channels but keep a channel axis of size 1
        average = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)

        # stack both summaries and turn them into one weight per location
        summaries = torch.cat([average, maximum], dim=1)
        return torch.sigmoid(self.conv(summaries))

    def forward(self, features):
        """Reweight each location of a [batch, channels, height, width] feature map."""
        # use one weight across every channel at its location
        return features * self.attention_map(features)


def build_encoder(variant):
    """Build an untrained ResNet-50 embedding network for one ablation variant.

    The layout matches the notebook so a saved model_state_dict loads with
    strict key checking: attention modules sit in nn.Sequential after layer4.
    Pretrained weights are not downloaded because a checkpoint replaces them.
    """
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")

    model = resnet50(weights=None)
    channels = model.fc.in_features
    model.fc = nn.Linear(channels, EMBEDDING_SIZE)

    # attach attention after the last stage, before global pooling
    if variant == "channel_attention":
        model.layer4 = nn.Sequential(model.layer4, ChannelAttention(channels))
    elif variant == "spatial_attention":
        model.layer4 = nn.Sequential(model.layer4, SpatialAttention())
    elif variant == "cbam":
        model.layer4 = nn.Sequential(
            model.layer4, ChannelAttention(channels), SpatialAttention()
        )
    return model


def attention_parameter_count(model):
    """Count parameters in the attention modules of a model built by build_encoder."""
    return sum(
        parameter.numel()
        for module in model.modules()
        if isinstance(module, (ChannelAttention, SpatialAttention))
        for parameter in module.parameters()
    )
