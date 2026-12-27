"""Odczyt całej tablicy: segmentacja (OpenCV) + klasyfikacja znaków (CNN) - etap 3.

Dwa tryby wyboru wariantu segmentacji:

- "heuristic" - wariant wybrany przez group_score z segment.py (tak jak w etapach 1-2),
                CNN tylko klasyfikuje jego ramki,
- "rerank"    - CNN klasyfikuje ramki WSZYSTKICH 16 wariantów, a wybierany jest ten, dla którego
                    group_score + ALPHA * pewność CNN - BETA * liczba ramek "noise"
                                + GAMMA * liczba odczytanych znaków
                jest największy. Pewność to średni logarytm prawdopodobieństwa przewidzianego znaku.
                GAMMA równoważy to, że średnia pewność premiuje warianty z MNIEJSZĄ liczbą ramek
                (łatwiej być pewnym 4 znaków niż 7).
                Pomysł: przy złej segmentacji (połówki znaków, zlepione znaki) sieć jest niepewna
                albo wskazuje "noise", więc taki wariant przegrywa.

W obu trybach ramki sklasyfikowane jako "noise" są pomijane w odczytanym napisie
(np. herb lub naklejka między znakami, która przeszła przez filtry segmentacji).

Użycie z linii poleceń:
    python experiments/cnn_segmentation/predict.py dataset/0310CRG.png [--mode heuristic] [--show]

Użycie w kodzie:
    reader = PlateReader()                 # domyślny checkpoint
    reading = reader.read(image_bgr)
    reading.text, reading.boxes, reading.char_confidences
"""
import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from common.data import CHECKPOINTS_DIR
from common.device import get_device
from cnn_segmentation.build_chars import CROP_SIZE, NOISE
from cnn_segmentation.model import load_checkpoint
from cnn_segmentation.segment import Box, Segmentation, crop_characters, segment_variants


# Wariant base z ablations.py, pierwsze ziarno (10), ustalone z góry - nie najlepsze
DEFAULT_CHECKPOINT = CHECKPOINTS_DIR / "cnn" / "base_seed10.pt"

# Zapasowe wagi trybu "rerank" - tylko dla checkpointu bez własnych wag. Normalnie wagi dobrane na val
# są zapisane w checkpoincie (ablations.py albo evaluate.py --split val --tune).
DEFAULT_ALPHA = 30.0
DEFAULT_BETA = 2.0
DEFAULT_GAMMA = 0.5


@dataclass
class VariantReading:
    """Odczyt jednego wariantu segmentacji."""
    segmentation: Segmentation
    probs: np.ndarray                   # n_ramek x n_klas, prawdopodobieństwa z softmax
    classes: list[str]

    @property
    def predicted(self) -> list[str]:
        return [self.classes[i] for i in self.probs.argmax(1)]

    @property
    def char_mask(self) -> np.ndarray:
        """True dla ramek uznanych za znak (a nie noise)."""
        return np.array([c != NOISE for c in self.predicted], dtype=bool)

    @property
    def text(self) -> str:
        return "".join(c for c in self.predicted if c != NOISE)

    @property
    def noise_count(self) -> int:
        return int((~self.char_mask).sum())

    @property
    def confidence(self) -> float:
        """Średni log-prawdopodobieństwa przewidzianego znaku na ramkach-znakach (<= 0)."""
        if len(self.probs) == 0 or not self.char_mask.any():
            return -10.0
        return float(np.log(self.probs[self.char_mask].max(1) + 1e-9).mean())


@dataclass
class PlateReading:
    text: str
    boxes: list[Box]                    # ramki znaków (bez noise), współrzędne oryginalnego obrazu
    char_confidences: list[float]       # prawdopodobieństwo każdego odczytanego znaku
    variant: str                        # wybrany wariant binaryzacji
    variants: list[VariantReading] = field(default_factory=list, repr=False)


def variant_score(v: VariantReading, alpha: float, beta: float, gamma: float) -> float:
    if not v.char_mask.any():
        return -1e9
    return (v.segmentation.score + alpha * v.confidence - beta * v.noise_count
            + gamma * int(v.char_mask.sum()))


def choose_variant(variants: list[VariantReading], mode: str = "rerank", alpha: float = DEFAULT_ALPHA,
                   beta: float = DEFAULT_BETA, gamma: float = DEFAULT_GAMMA) -> VariantReading:
    if mode == "heuristic":
        return max(variants, key=lambda v: v.segmentation.score)
    if mode == "rerank":
        return max(variants, key=lambda v: variant_score(v, alpha, beta, gamma))
    raise ValueError(f"Nieznany tryb: {mode}")


def to_tensor(crops: list[np.ndarray]) -> torch.Tensor:
    """uint8 32x32 -> B x 1 x 32 x 32 w [-1, 1] (tak jak build_transforms(train=False))."""
    array = np.stack(crops).astype(np.float32) / 255.0
    return torch.from_numpy((array - 0.5) / 0.5).unsqueeze(1)


class PlateReader:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str | None = None,
                 mode: str = "rerank", alpha: float | None = None, beta: float | None = None,
                 gamma: float | None = None):
        self.device = device or get_device()
        self.model, info = load_checkpoint(Path(checkpoint), self.device)
        self.classes = info["classes"]
        # Wagi: podane jawnie > zapisane w checkpoincie > domyślne
        saved = info.get("rerank_weights", {})
        self.mode = mode
        self.alpha = alpha if alpha is not None else saved.get("alpha", DEFAULT_ALPHA)
        self.beta = beta if beta is not None else saved.get("beta", DEFAULT_BETA)
        self.gamma = gamma if gamma is not None else saved.get("gamma", DEFAULT_GAMMA)

    @torch.no_grad()
    def classify(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, len(self.classes)), np.float32)
        logits = self.model(to_tensor(crops).to(self.device))
        return torch.softmax(logits, dim=1).cpu().numpy()

    def read_variants(self, image: np.ndarray) -> list[VariantReading]:
        """Klasyfikuje ramki wszystkich 16 wariantów segmentacji jednym przebiegiem sieci.

        Wiele wariantów daje identyczne ramki - takie wycinki są klasyfikowane tylko raz.
        """
        segmentations = segment_variants(image)

        crops, positions, cache = [], [], {}
        for seg in segmentations:
            dark_text = "_dark" in seg.variant
            key = (dark_text, tuple((b.x, b.y, b.w, b.h) for b in seg.boxes))
            if key not in cache:
                cache[key] = (len(crops), len(seg.boxes))
                crops.extend(crop_characters(image, seg.boxes, size=CROP_SIZE, dark_text=dark_text))
            positions.append(cache[key])

        probs = self.classify(crops)
        return [VariantReading(seg, probs[start:start + n], self.classes)
                for seg, (start, n) in zip(segmentations, positions)]

    def read(self, image: np.ndarray) -> PlateReading:
        variants = self.read_variants(image)
        chosen = choose_variant(variants, self.mode, self.alpha, self.beta, self.gamma)
        mask = chosen.char_mask
        return PlateReading(
            text=chosen.text,
            boxes=[b for b, keep in zip(chosen.segmentation.boxes, mask) if keep],
            char_confidences=chosen.probs[mask].max(1).round(4).tolist(),
            variant=chosen.segmentation.variant,
            variants=variants,
        )


def main():
    parser = argparse.ArgumentParser(description="Odczyt tablicy: segmentacja + CNN")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mode", choices=["rerank", "heuristic"], default="rerank")
    parser.add_argument("--show", action="store_true", help="pokaż obraz z ramkami")
    args = parser.parse_args()

    reader = PlateReader(args.checkpoint, mode=args.mode)
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path}: nie udało się wczytać")
            continue
        reading = reader.read(image)
        confidences = " ".join(f"{c}:{p:.2f}" for c, p in zip(reading.text, reading.char_confidences))
        print(f"{path.name}: {reading.text}   [{reading.variant}]   {confidences}")

        if args.show:
            vis = image.copy()
            for b in reading.boxes:
                cv2.rectangle(vis, (b.x, b.y), (b.x2, b.y2), (0, 200, 0), max(1, image.shape[0] // 100))
            cv2.imshow(reading.text, vis)
            cv2.waitKey(0)


if __name__ == "__main__":
    main()
