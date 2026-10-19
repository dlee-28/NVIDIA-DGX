import torch

from src.models.cbam import CBAM, ChannelAttention, SpatialAttention
from src.models.resnet_cbam import build_model, resnet18_cbam, resnet50_cbam


def test_channel_attention_shape():
    x = torch.randn(2, 64, 16, 16)
    attn = ChannelAttention(64)
    out = attn(x)
    assert out.shape == x.shape


def test_spatial_attention_shape():
    x = torch.randn(2, 64, 16, 16)
    attn = SpatialAttention()
    out = attn(x)
    assert out.shape == x.shape


def test_cbam_shape():
    x = torch.randn(2, 128, 8, 8)
    cbam = CBAM(128)
    out = cbam(x)
    assert out.shape == x.shape


def test_resnet18_cbam_forward():
    model = resnet18_cbam(in_channels=1, num_classes=9)
    x = torch.randn(4, 1, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 9)


def test_resnet50_cbam_forward():
    model = resnet50_cbam(in_channels=1, num_classes=9)
    x = torch.randn(2, 1, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 9)


def test_build_model_registry():
    model = build_model(arch="resnet18_cbam", in_channels=1, num_classes=9)
    x = torch.randn(2, 1, 32, 32)
    logits = model(x)
    assert logits.shape == (2, 9)


def test_return_features():
    model = resnet18_cbam(in_channels=1, num_classes=9)
    x = torch.randn(1, 1, 64, 64)
    logits, features = model(x, return_features=True)
    assert logits.shape == (1, 9)
    assert features.dim() == 4
