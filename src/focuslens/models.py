"""Model klasifikasi klip: encoder frame CNN + agregasi temporal + head 3 kelas.

Input [B, T, 3, H, W] yang sudah dinormalisasi ImageNet, output logit [B, 3].
"""
import torch
from torch import nn
from torchvision import models

from focuslens.labels import CLASSES


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class ScratchCNN(nn.Module):
    """CNN kecil dari nol: 4 blok conv 112 -> 7, lalu global average pooling."""
    out_dim = 256

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128),
                                 conv_block(128, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class PretrainedCNN(nn.Module):
    """Backbone ImageNet; hanya `trainable_blocks` blok fitur terakhir yang ikut dilatih."""

    def __init__(self, name: str, trainable_blocks: int = 2, pretrained: bool = True):
        super().__init__()
        if name == "mobilenet_v3_small":
            m = models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
            self.out_dim = 576
        elif name == "efficientnet_b0":
            m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
            self.out_dim = 1280
        else:
            raise ValueError(name)
        self.features, self.pool = m.features, nn.AdaptiveAvgPool2d(1)
        self.frozen = self.features[:-trainable_blocks]
        for p in self.frozen.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen.eval()  # statistik BatchNorm bagian beku tetap dari ImageNet
        return self

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class FocusNet(nn.Module):
    def __init__(self, backbone: str = "scratch", temporal: str = "mean", hidden: int = 128,
                 dropout: float = 0.2, pretrained: bool = True):
        super().__init__()
        self.encoder = ScratchCNN() if backbone == "scratch" else PretrainedCNN(backbone, pretrained=pretrained)
        dim = self.encoder.out_dim
        self.temporal = temporal
        if temporal == "gru":
            self.gru = nn.GRU(dim, hidden, batch_first=True)
            dim = hidden
        elif temporal != "mean":
            raise ValueError(temporal)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, len(CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        z = self.encoder(x.flatten(0, 1)).view(b, t, -1)
        z = z.mean(1) if self.temporal == "mean" else self.gru(z)[1][-1]
        return self.head(z)


class Head(nn.Module):
    """Classifier kecil di atas urutan fitur [B, T, D]."""

    def __init__(self, dim: int, pool: str, hidden: int, dropout: float):
        super().__init__()
        self.gru = nn.GRU(dim, hidden, batch_first=True) if pool == "gru" else None
        if pool == "mlp":
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, len(CLASSES)))
        else:
            self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden if self.gru else dim, len(CLASSES)))

    def forward(self, z):
        return self.out(self.gru(z)[1][-1] if self.gru else z.mean(1))


class FusionNet(nn.Module):
    """E6: rata-rata embedding MobileNetV3 beku digabung statistik perilaku wajah [B, BEHAVIOR]."""
    BEHAVIOR = 291

    def __init__(self, pool: str = "mean", hidden: int = 32, dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        self.encoder = PretrainedCNN("mobilenet_v3_small", pretrained=pretrained)
        self.encoder.requires_grad_(False)
        dim = self.encoder.out_dim + self.BEHAVIOR
        self.register_buffer("mu", torch.zeros(dim))
        self.register_buffer("sd", torch.ones(dim))
        self.head = Head(dim, pool, hidden, dropout)

    def forward(self, x: torch.Tensor, behavior: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        z = torch.cat([self.encoder(x.flatten(0, 1)).view(b, t, -1).mean(1), behavior], 1)
        return self.head(((z - self.mu) / self.sd)[:, None])


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    return total, sum(p.numel() for p in model.parameters() if p.requires_grad)
