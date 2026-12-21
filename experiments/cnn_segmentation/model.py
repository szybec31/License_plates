"""Mała sieć konwolucyjna do klasyfikacji pojedynczych znaków 32x32 (etap 3).

Architektura w stylu VGG:

    wejście 1x32x32
    blok 1: [Conv3x3 -> BN -> ReLU] x convs_per_block -> MaxPool 2x2   ->  width   x 16x16
    blok 2: [Conv3x3 -> BN -> ReLU] x convs_per_block -> MaxPool 2x2   -> 2*width  x  8x8
    blok 3: [Conv3x3 -> BN -> ReLU] x convs_per_block -> MaxPool 2x2   -> 4*width  x  4x4
    Flatten -> Dropout -> Linear(hidden) -> ReLU -> Dropout -> Linear(num_classes)

Liczba bloków, szerokość i dropout są parametrami - służą do ablacji (głębokość sieci).
"""
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn


def conv_block(in_channels: int, out_channels: int, convs: int) -> nn.Sequential:
    layers = []
    for i in range(convs):
        layers += [
            nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=3, padding=1,
                      bias=False),   # bias zbędny, bo zaraz jest BatchNorm
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class CharCNN(nn.Module):
    def __init__(self, num_classes: int, blocks: int = 3, width: int = 32, convs_per_block: int = 2,
                 hidden: int = 256, dropout: float = 0.3, input_size: int = 32):
        super().__init__()

        channels = [1] + [width * 2 ** i for i in range(blocks)]          # np. 1, 32, 64, 128
        self.features = nn.Sequential(*[
            conv_block(channels[i], channels[i + 1], convs_per_block) for i in range(blocks)
        ])

        spatial = input_size // 2 ** blocks                                # 32 / 8 = 4
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * spatial * spatial, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: B x 1 x 32 x 32 (znormalizowane do [-1, 1]) -> logity B x num_classes."""
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config, num_classes: int) -> CharCNN:
    """Tworzy sieć na podstawie konfiguracji treningu (TrainConfig albo słownika)."""
    cfg = config if isinstance(config, dict) else asdict(config)
    return CharCNN(num_classes, blocks=cfg["blocks"], width=cfg["width"],
                   convs_per_block=cfg["convs_per_block"], hidden=cfg["hidden"], dropout=cfg["dropout"])


def save_checkpoint(path: Path, model: CharCNN, config, classes: list[str], metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": config if isinstance(config, dict) else asdict(config),
        "classes": classes,
        "metrics": metrics,
    }, path)


def save_rerank_weights(path: Path, alpha: float, beta: float, gamma: float):
    """Dopisuje do checkpointu wagi trybu rerank dobrane na val dla tej właśnie sieci."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["rerank_weights"] = {"alpha": alpha, "beta": beta, "gamma": gamma}
    torch.save(checkpoint, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[CharCNN, dict]:
    """Wczytuje sieć w trybie eval. Zwraca (model, cały checkpoint z konfiguracją i klasami)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["config"], len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
