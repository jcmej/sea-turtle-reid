"""Train baseline and attention variants on SeaTurtleID2022."""

import random
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import SeaTurtleDataset

random.seed(42)
torch.manual_seed(42)

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

print(f'Device: {device}')


# Inspect dataset splits


train_data = SeaTurtleDataset(split='train', quality_filter=True)
validation_data = SeaTurtleDataset(split='valid', quality_filter=True)
test_data = SeaTurtleDataset(split='test', quality_filter=True)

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


# Prepare a batch


image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = SeaTurtleDataset(
    split='train',
    quality_filter=True,
    transform=image_transform
)

# keep batch order independent of model initialization
shuffle_generator = torch.Generator()
shuffle_generator.manual_seed(42)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True,
    num_workers=0,
    generator=shuffle_generator,
)

image, labels = next(iter(train_loader))

print(f'Images: {image.shape}')
print(f'Labels: {labels.shape}')
print(f'Classes: {len(train_dataset.identity_to_label)}')


# Define channel attention


from torch import nn


class ChannelAttention(nn.Module):
    """Apply one weight per feature channel. Based on CBAM."""
    def __init__(self, channels, reduction=16):
        """Build the shared two-layer MLP used for channel weights."""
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


# Define spatial attention


class SpatialAttention(nn.Module):
    """CBAM spatial attention (Woo et al., 2018, section 3.1).

    Learns one weight in [0, 1] per spatial location and multiplies it into
    every channel at that location. The input and output are both shaped
    [batch, channels, height, width].
    """

    def __init__(self, kernel_size=7):
        """Build the 7x7 convolution that turns pooled maps into weights."""
        super().__init__()

        # two input maps (channel average and channel max) become one weight map
        # padding keeps the height and width unchanged
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, features):
        """Reweight each location of a [batch, channels, height, width] feature map."""
        # summarize every location across channels but keep a channel axis of size 1
        average = features.mean(dim=1, keepdim=True)
        maximum = features.amax(dim=1, keepdim=True)

        # stack both summaries and turn them into one weight per location
        summaries = torch.cat([average, maximum], dim=1)
        weights = torch.sigmoid(self.conv(summaries))

        # use one weight across every channel at its location
        return features * weights


# Define the shared model setup


from torchvision.models import ResNet50_Weights, resnet50
from pytorch_metric_learning.losses import ArcFaceLoss

embedding_size = 128


def build_model():
    """Load the pretrained backbone and initialize the embedding and ArcFace layers."""
    # start the shared layers from the same seed
    torch.manual_seed(42)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

    # swap the ImageNet classifier for our embedding layer
    feature_count = model.fc.in_features
    model.fc = nn.Linear(feature_count, embedding_size)

    arcface = ArcFaceLoss(
        num_classes=len(train_dataset.identity_to_label),
        embedding_size=embedding_size,
    )
    return model, arcface


# Define a training step


def train_batch(model, arcface, optimizer, images, labels):
    """Update the model on one batch and return its loss and embedding shape."""
    model.train()
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    embeddings = model(images)
    loss = arcface(embeddings, labels)

    if not torch.isfinite(loss).item():
        raise RuntimeError('Training loss is not finite')

    loss.backward()
    optimizer.step()

    return loss.item(), embeddings.shape


# Set up validation and gallery matching


from torch.nn import functional as F

validation_dataset = SeaTurtleDataset(
    split='valid',
    quality_filter=True,
    transform=image_transform
)

gallery_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0
)

@torch.inference_mode()
def collect_embeddings(encoder, loader):
    """Collect normalized embeddings and labels in dataset order."""
    encoder.eval()
    embedding_batches = []
    label_batches = []

    for images, labels in loader:
        embeddings = encoder(images.to(device))
        embeddings = F.normalize(embeddings, dim=1)

        embedding_batches.append(embeddings.cpu())
        label_batches.append(labels)

    return torch.cat(embedding_batches), torch.cat(label_batches)


def evaluate_rank_1(encoder):
    """Match validation images against the training gallery."""
    gallery_embeddings, gallery_labels = collect_embeddings(encoder, gallery_loader)
    valid_embeddings, valid_labels = collect_embeddings(encoder, validation_loader)

    similarities = valid_embeddings @ gallery_embeddings.T
    best_match_indices = similarities.argmax(dim=1)
    predicted_labels = gallery_labels[best_match_indices]

    correct_matches = predicted_labels == valid_labels
    return correct_matches.float().mean().item()


# Define the shared training loop


import csv
from datetime import datetime
from pathlib import Path

def run_training(model, arcface, variant, num_epochs=10):
    """Train one variant, log each epoch, and save the best validation checkpoint."""
    # reset the batch order each time we start a run
    shuffle_generator.manual_seed(42)

    # move every layer to the device before creating the optimizer
    model = model.to(device)
    arcface = arcface.to(device)

    # ArcFace has its own trainable identity weights
    optimizer = torch.optim.AdamW(
        [
            {'params': model.parameters()},
            {'params': arcface.parameters()},
        ],
        lr=1e-4,
    )

    run_name = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run_dir = Path('runs') / variant / run_name
    run_dir.mkdir(parents=True)
    metrics_path = run_dir / 'metrics.csv'
    checkpoint_path = run_dir / 'best_model.pt'

    best_rank_1 = -1.0
    best_epoch = 0

    with metrics_path.open('w', newline='') as metrics_file:
        writer = csv.writer(metrics_file)
        writer.writerow(['epoch', 'training_loss', 'validation_rank_1'])

        for epoch in range(1, num_epochs + 1):
            total_loss = 0.0
            images_seen = 0

            for images, labels in train_loader:
                batch_loss, _ = train_batch(model, arcface, optimizer, images, labels)

                batch_size = labels.size(0)
                total_loss += batch_loss * batch_size
                images_seen += batch_size

            average_loss = total_loss / images_seen
            rank_1 = evaluate_rank_1(model)

            # keep the weights from the best epoch
            if rank_1 > best_rank_1:
                checkpoint = {
                    'variant': variant,
                    'epoch': epoch,
                    'validation_rank_1': rank_1,
                    'embedding_size': embedding_size,
                    'identity_to_label': train_dataset.identity_to_label,
                    'model_state_dict': model.state_dict(),
                }
                temp_path = checkpoint_path.with_suffix('.tmp')
                torch.save(checkpoint, temp_path)
                temp_path.replace(checkpoint_path)

                best_rank_1 = rank_1
                best_epoch = epoch

            writer.writerow([epoch, average_loss, rank_1])
            metrics_file.flush()
            print(f'Epoch {epoch}/{num_epochs} | loss {average_loss:.3f} | rank-1 {rank_1:.1%}')

    print(f'Best validation rank-1 {best_rank_1:.1%} at epoch {best_epoch}')
    print(f'Best checkpoint {checkpoint_path}')
    print(f'Epoch metrics {metrics_path}')


# Train the baseline


baseline_model, baseline_arcface = build_model()
run_training(baseline_model, baseline_arcface, 'baseline')


# Train with channel attention


channel_model, channel_arcface = build_model()

# wrap the last stage so attention runs before global pooling
attention = ChannelAttention(channels=channel_model.fc.in_features)
channel_model.layer4 = nn.Sequential(channel_model.layer4, attention)

run_training(channel_model, channel_arcface, 'channel_attention')


# Check an attention model before training


def check_attention_model(model, attention_blocks):
    """Confirm the model outputs 128-d embeddings and owns every attention parameter.

    model: a ResNet-50 from build_model() with attention attached to layer4.
    attention_blocks: the attention modules that were attached.
    Raises RuntimeError if either check fails.
    """
    # use a separate generator so the check does not change the global random state
    generator = torch.Generator().manual_seed(0)
    dummy_images = torch.randn(2, 3, 224, 224, generator=generator)

    # eval mode leaves batch norm statistics untouched
    model.eval()
    with torch.no_grad():
        embeddings = model(dummy_images)

    if tuple(embeddings.shape) != (2, embedding_size):
        raise RuntimeError(
            f'Expected embeddings shaped (2, {embedding_size}), got {tuple(embeddings.shape)}'
        )

    # check that the model owns each attention parameter
    model_parameter_ids = {id(parameter) for parameter in model.parameters()}
    attention_parameter_count = 0
    for block in attention_blocks:
        for parameter in block.parameters():
            if id(parameter) not in model_parameter_ids:
                raise RuntimeError(f'{type(block).__name__} is not attached to the model')
            attention_parameter_count += parameter.numel()

    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f'Embeddings: {tuple(embeddings.shape)}')
    print(
        f'Attention parameters: {attention_parameter_count:,} '
        f'of {total_parameter_count:,} model parameters'
    )


# Train with spatial attention


spatial_model, spatial_arcface = build_model()

# wrap the last stage so attention runs before global pooling
spatial_attention = SpatialAttention()
spatial_model.layer4 = nn.Sequential(spatial_model.layer4, spatial_attention)

check_attention_model(spatial_model, [spatial_attention])
run_training(spatial_model, spatial_arcface, 'spatial_attention')


# Train with CBAM


cbam_model, cbam_arcface = build_model()

# apply channel attention before spatial attention
cbam_channel = ChannelAttention(channels=cbam_model.fc.in_features)
cbam_spatial = SpatialAttention()
cbam_model.layer4 = nn.Sequential(cbam_model.layer4, cbam_channel, cbam_spatial)

check_attention_model(cbam_model, [cbam_channel, cbam_spatial])
run_training(cbam_model, cbam_arcface, 'cbam')
