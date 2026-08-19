"""ResNet backbones (BasicBlock / Bottleneck) with CBAM attention fused into
every residual block, adapted for single-channel wafer map input.

Built from scratch (rather than patching torchvision's pretrained ResNet) so
that CBAM can be inserted cleanly before the residual addition, per the
original CBAM paper, and so the stem can be adapted for small, single-channel
wafer-map inputs without fighting ImageNet-pretrained weights.
"""
from typing import List, Type, Union

import torch
import torch.nn as nn

from src.models.cbam import CBAM


class BasicBlockCBAM(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, reduction_ratio: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(planes * self.expansion, reduction_ratio)

        self.downsample = None
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.cbam(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class BottleneckCBAM(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1, reduction_ratio: int = 16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(planes * self.expansion, reduction_ratio)

        self.downsample = None
        if stride != 1 or in_planes != planes * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.cbam(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class ResNetCBAM(nn.Module):
    def __init__(
        self,
        block: Type[Union[BasicBlockCBAM, BottleneckCBAM]],
        layers: List[int],
        in_channels: int = 1,
        num_classes: int = 9,
        reduction_ratio: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_planes = 64

        # Stem: adapted for small, single-channel wafer-map inputs (no aggressive
        # downsampling before the first residual stage, since wafer maps are
        # already low resolution, e.g. 64x64).
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1, reduction_ratio=reduction_ratio)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, reduction_ratio=reduction_ratio)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, reduction_ratio=reduction_ratio)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, reduction_ratio=reduction_ratio)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, block, planes, num_blocks, stride, reduction_ratio):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, reduction_ratio))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        features = self.layer4(x)  # useful for CBAM defect-localization maps
        x = self.avgpool(features)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.fc(x)
        if return_features:
            return logits, features
        return logits


def resnet18_cbam(in_channels=1, num_classes=9, reduction_ratio=16, dropout=0.2) -> ResNetCBAM:
    return ResNetCBAM(BasicBlockCBAM, [2, 2, 2, 2], in_channels, num_classes, reduction_ratio, dropout)


def resnet50_cbam(in_channels=1, num_classes=9, reduction_ratio=16, dropout=0.2) -> ResNetCBAM:
    return ResNetCBAM(BottleneckCBAM, [3, 4, 6, 3], in_channels, num_classes, reduction_ratio, dropout)


_MODEL_REGISTRY = {
    "resnet18_cbam": resnet18_cbam,
    "resnet50_cbam": resnet50_cbam,
}


def build_model(
    arch: str = "resnet50_cbam",
    in_channels: int = 1,
    num_classes: int = 9,
    cbam_reduction_ratio: int = 16,
    dropout: float = 0.2,
) -> ResNetCBAM:
    if arch not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown arch '{arch}'. Available: {list(_MODEL_REGISTRY.keys())}")
    return _MODEL_REGISTRY[arch](
        in_channels=in_channels,
        num_classes=num_classes,
        reduction_ratio=cbam_reduction_ratio,
        dropout=dropout,
    )
