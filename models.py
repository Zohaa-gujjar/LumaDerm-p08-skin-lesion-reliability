"""
models.py
Network definitions.

Person 1 (Zohaa): BaselineCNN, build_model, count_parameters.  (behaviour unchanged)
Person 2 (Moteba): pretrained ResNet-18 / DeiT-small models, helpers for
                   Person 3's MC dropout, and a head check.

Every pretrained model has the same layout, so train.py, gradcam.py and
Person 3's code can treat them all the same way:

    model.backbone   -> the pretrained feature extractor (outputs a vector)
    model.head       -> the classifier. It ALWAYS ends in  Dropout(0.3) -> Linear(..., 7)
    model.target_layer -> the last conv block (layer4), used by Grad-CAM

Model names for build_model():
    "baseline_cnn"          B0/B1  small CNN from scratch (Person 1)
    "resnet18_frozen"       B2a    frozen ImageNet ResNet-18 + Dropout + Linear(512, 7)
    "resnet18_frozen_mlp"   B2a+   frozen ResNet-18 + Linear(512,256)-ReLU-Dropout-Linear(256,7)
    "resnet18_ft"           B2b/B3 same network as B2a, every layer trainable
    "deit_small_ft"         optional ViT comparison (timm)
"""

import torch.nn as nn


# =================================================================== Person 1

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


# =================================================================== Person 2

DROPOUT_P = 0.3     # fixed by the work division: Person 3 needs it for MC dropout


def make_head(in_features, num_classes=7, kind="linear", p=DROPOUT_P, hidden=256):
    """Classifier head. The LAST two layers are always Dropout(p) -> Linear.

    kind="linear": Dropout -> Linear(in, 7)
    kind="mlp":    Linear(in, 256) -> ReLU -> Dropout -> Linear(256, 7)
    """
    if kind == "linear":
        return nn.Sequential(nn.Dropout(p), nn.Linear(in_features, num_classes))
    if kind == "mlp":
        return nn.Sequential(nn.Linear(in_features, hidden), nn.ReLU(inplace=True),
                             nn.Dropout(p), nn.Linear(hidden, num_classes))
    raise ValueError(f"unknown head kind: {kind}")


class TransferNet(nn.Module):
    """Pretrained backbone + small head, with the freezing logic built in.

    Why freezing is more than requires_grad=False: a frozen ResNet still has
    BatchNorm layers, and model.train() would keep updating their running
    mean/variance with every batch. The "frozen" features would then slowly
    drift, and the checkpoint would no longer match plain ImageNet features.
    So when frozen, train() keeps the backbone in eval mode: BN uses its
    ImageNet statistics and only the head (and its dropout) is in train mode.
    """

    def __init__(self, backbone, feat_dim, head, freeze_backbone, target_layer=None):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.feat_dim = feat_dim
        self.freeze_backbone = freeze_backbone
        self._target_layer = target_layer
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()           # keep BatchNorm statistics fixed
        return self

    def forward(self, x):
        return self.head(self.backbone(x))

    @property
    def target_layer(self):
        """Layer Grad-CAM looks at (last conv block)."""
        return self._target_layer

    def backbone_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_parameters(self):
        return list(self.head.parameters())


def _resnet18(pretrained):
    import torchvision
    if pretrained:
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=weights)
    else:                                   # random weights: only for unit tests
        net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Identity()                  # backbone now outputs the 512-d vector
    return net


def build_resnet18(freeze_backbone, head_kind="linear", num_classes=7, pretrained=True):
    backbone = _resnet18(pretrained)
    head = make_head(512, num_classes, head_kind)
    return TransferNet(backbone, 512, head, freeze_backbone,
                       target_layer=backbone.layer4)


def build_deit_small(num_classes=7, pretrained=True):
    """Optional ViT comparison: DeiT-small from timm, fine-tuned like B3."""
    import timm
    backbone = timm.create_model("deit_small_patch16_224", pretrained=pretrained,
                                 num_classes=0)            # outputs the 384-d CLS vector
    head = make_head(backbone.num_features, num_classes, "linear")
    return TransferNet(backbone, backbone.num_features, head, freeze_backbone=False,
                       target_layer=backbone.blocks[-1].norm1)


# ------------------------------------------------------------ MC dropout help

def enable_mc_dropout(model):
    """Eval mode everywhere EXCEPT the Dropout layers (for Person 3's MC dropout).

    BatchNorm keeps its learned statistics, but every Dropout layer stays
    random, so repeated forward passes give different outputs.
    """
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    return model


def verify_dropout_head(model):
    """Check the rule 'Dropout right before the final Linear'. Returns the p.

    Raises AssertionError for models that break it, so a bad model is found
    before Person 3 builds MC dropout on top of it.
    """
    assert hasattr(model, "head"), "model has no .head (is this a TransferNet?)"
    layers = [m for m in model.head.modules() if not isinstance(m, nn.Sequential)]
    assert len(layers) >= 2, "head needs at least Dropout -> Linear"
    assert isinstance(layers[-1], nn.Linear), "last head layer must be Linear"
    assert isinstance(layers[-2], nn.Dropout), "Dropout must come right before the final Linear"
    assert layers[-1].out_features == 7, "final Linear must have 7 outputs"
    return layers[-2].p


# ----------------------------------------------------------------- registry

def build_model(name, num_classes=7, pretrained=True):
    """Create a model from its name (see the list at the top of this file).

    pretrained=False only exists so unit tests can run without downloading
    ImageNet weights; every real experiment uses the default True.
    """
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "resnet18_frozen":
        return build_resnet18(True, "linear", num_classes, pretrained)
    if name == "resnet18_frozen_mlp":
        return build_resnet18(True, "mlp", num_classes, pretrained)
    if name == "resnet18_ft":
        return build_resnet18(False, "linear", num_classes, pretrained)
    if name == "deit_small_ft":
        return build_deit_small(num_classes, pretrained)
    raise ValueError(f"unknown model name: {name}")


def count_parameters(model, trainable_only=True):
    """Number of parameters. For a frozen model, trainable_only=True counts
    only the head, so the report table should also show the total."""
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad or not trainable_only)
