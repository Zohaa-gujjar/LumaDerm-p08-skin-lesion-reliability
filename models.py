"""
models.py
Network definitions. Written by Zohaa (Person 1).

For now only the common baseline from the project brief. Person 2 adds the
pretrained ResNet-18 to build_model() later, so every script can create a
model just by its name.
"""

import torch.nn as nn


class BaselineCNN(nn.Module):
    """The exact baseline from the CS320 brief.

    3 blocks of  Conv 3x3 (padding 1) -> ReLU -> MaxPool 2x2
    with 32, 64 and 128 filters, then global average pooling and one linear
    layer to the 7 class logits.

    Shapes for a 224x224 RGB image:
      input            3 x 224 x 224
      after block 1   32 x 112 x 112
      after block 2   64 x  56 x  56
      after block 3  128 x  28 x  28
      after GAP      128           (average of each 28x28 feature map)
      output           7           (logits, no softmax: the loss does that)

    padding=1 keeps the size the same through each 3x3 conv, so only the
    max-pooling halves it. No batch norm and no dropout, because the brief's
    baseline doesn't have them.
    """

    def __init__(self, num_classes=7, in_channels=3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),
            block(32, 64),
            block(64, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)      # global average pooling
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)              # (batch, 128, 1, 1) -> (batch, 128)
        return self.classifier(x)


def build_model(name, num_classes=7):
    """Create a model from its name. Person 2: add 'resnet18' etc. here."""
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    raise ValueError(f"unknown model name: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
