"""CRNN: warstwy konwolucyjne -> BiLSTM po osi szerokości -> klasyfikator dla CTC (etap 4).

    wejście 1 x 32 x 128
    [Conv3x3 -> BN -> ReLU] (w)        -> MaxPool 2x2    ->   w x 16 x 64
    [Conv3x3 -> BN -> ReLU] (2w)       -> MaxPool 2x2    ->  2w x  8 x 32
    [Conv3x3 -> BN -> ReLU] x2 (4w)    -> MaxPool (2,1)  ->  4w x  4 x 32
    [Conv3x3 -> BN -> ReLU] x2 (4w)    -> MaxPool (2,1)  ->  4w x  2 x 32
    średnia po wysokości                                 ->  4w x  1 x 32
    sekwencja 32 kroków (kolumny obrazu) -> BiLSTM x lstm_layers -> Linear(NUM_CLASSES)

conv_blocks (2-4) to liczba bloków powyżej, licząc od góry: 3 = bez ostatniego bloku (wyjście 4w),
2 = tylko dwa pierwsze (wyjście 2w). Szerokość jest zmniejszana tylko w dwóch pierwszych blokach,
więc liczba kroków CTC się nie zmienia; resztę wysokości uśrednia średnia po wysokości.

Pooling (2,1) zmniejsza tylko wysokość, więc po szerokości zostaje 32 kroki czasowe - dużo więcej
niż najdłuższa etykieta (CTC potrzebuje T >= długość etykiety + liczba powtórzonych znaków obok siebie).
"""
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from common.data import ALPHABET


def conv_bn(in_channels: int, out_channels: int) -> list[nn.Module]:
    return [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, num_classes: int, width: int = 64, lstm_hidden: int = 128, lstm_layers: int = 2,
                 dropout: float = 0.3, conv_blocks: int = 4):
        super().__init__()
        if not 2 <= conv_blocks <= 4:
            raise ValueError(f"conv_blocks musi być z zakresu 2-4, jest {conv_blocks}")
        w = width
        blocks = [
            [*conv_bn(1, w), nn.MaxPool2d(2)],
            [*conv_bn(w, 2 * w), nn.MaxPool2d(2)],
            [*conv_bn(2 * w, 4 * w), *conv_bn(4 * w, 4 * w), nn.MaxPool2d((2, 1))],
            [*conv_bn(4 * w, 4 * w), *conv_bn(4 * w, 4 * w), nn.MaxPool2d((2, 1))],
        ][:conv_blocks]
        self.features = nn.Sequential(*[layer for block in blocks for layer in block])
        channels = [w, 2 * w, 4 * w, 4 * w][conv_blocks - 1]
        self.dropout = nn.Dropout(dropout)
        # lstm_layers=0 - ablacja: klasyfikator bezpośrednio na kolumnach cech CNN, bez kontekstu sekwencji
        self.rnn = nn.LSTM(channels, lstm_hidden, num_layers=lstm_layers, bidirectional=True,
                           batch_first=True, dropout=dropout if lstm_layers > 1 else 0.0) if lstm_layers > 0 else None
        self.classifier = nn.Linear(2 * lstm_hidden if lstm_layers > 0 else channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """B x 1 x H x W -> logity B x T x C (T = W / 4)."""
        f = self.features(x).mean(dim=2)          # B x C x T
        f = self.dropout(f.permute(0, 2, 1))      # B x T x C
        if self.rnn is not None:
            f, _ = self.rnn(f)
        return self.classifier(self.dropout(f))


def greedy_decode(logits: torch.Tensor, blank: int = 0) -> tuple[list[str], list[float]]:
    """Dekodowanie greedy CTC: argmax w każdym kroku, sklejenie powtórzeń, usunięcie blanków.

    Zwraca teksty oraz pewność odczytu (średnie prawdopodobieństwo wybranych znaków).
    """
    probs = logits.softmax(-1)
    best_prob, best = probs.max(-1)                # B x T
    texts, confidences = [], []
    for seq, seq_prob in zip(best.tolist(), best_prob.tolist()):
        chars, char_probs, prev = [], [], blank
        for idx, p in zip(seq, seq_prob):
            if idx != blank and idx != prev:
                chars.append(ALPHABET[idx - 1])
                char_probs.append(p)
            prev = idx
        texts.append("".join(chars))
        confidences.append(sum(char_probs) / len(char_probs) if char_probs else 0.0)
    return texts, confidences


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(config, num_classes: int) -> CRNN:
    cfg = config if isinstance(config, dict) else asdict(config)
    return CRNN(num_classes, width=cfg["width"], lstm_hidden=cfg["lstm_hidden"],
                lstm_layers=cfg["lstm_layers"], dropout=cfg["dropout"],
                conv_blocks=cfg.get("conv_blocks", 4))     # starsze checkpointy nie mają tego pola


def save_checkpoint(path: Path, model: CRNN, config, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "config": config if isinstance(config, dict) else asdict(config),
        "alphabet": ALPHABET,
        "metrics": metrics,
    }, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[CRNN, dict]:
    """Wczytuje sieć w trybie eval. Zwraca (model, cały checkpoint)."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["config"], len(checkpoint["alphabet"]) + 1)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint
