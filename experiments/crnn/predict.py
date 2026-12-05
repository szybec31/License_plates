"""Odczyt tablicy modelem CRNN (etap 4) - bez segmentacji, cały obraz naraz.

Użycie z linii poleceń:
    python experiments/crnn/predict.py dataset/0310CRG.png [--checkpoint ...]

Użycie w kodzie:
    reader = CRNNReader()                  # domyślny checkpoint
    text, confidence = reader.read(image_bgr)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from common.data import ROOT_DIR
from crnn.dataset import build_transforms, preprocess
from crnn.model import greedy_decode, load_checkpoint


# Model końcowy wybrany na val (najwyższa dokładność tablic, przy remisie niższy CER, potem wyższa
# średnia z 10 ostatnich epok): wejście 48x192, margines 4%, 250 epok - wariant h48w192_e250
DEFAULT_CHECKPOINT = ROOT_DIR / "experiments" / "checkpoints" / "crnn" / "h48w192_e250.pt"


class CRNNReader:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.info = load_checkpoint(Path(checkpoint), self.device)
        self.transform = build_transforms(train=False)
        # Rozmiar wejścia z konfiguracji treningu (starsze checkpointy: 32 x 128 bez marginesu)
        cfg = self.info["config"]
        self.size = (cfg.get("img_height", 32), cfg.get("img_width", 128), cfg.get("pad", 0.0))

    def to_tensor(self, image: np.ndarray) -> torch.Tensor:
        return self.transform(torch.from_numpy(preprocess(image, *self.size)).unsqueeze(0))

    @torch.no_grad()
    def read_batch(self, images: list[np.ndarray], batch_size: int = 128) -> tuple[list[str], list[float]]:
        texts, confidences = [], []
        for i in range(0, len(images), batch_size):
            batch = torch.stack([self.to_tensor(im) for im in images[i:i + batch_size]]).to(self.device)
            t, c = greedy_decode(self.model(batch))
            texts += t
            confidences += c
        return texts, confidences

    def read(self, image: np.ndarray) -> tuple[str, float]:
        texts, confidences = self.read_batch([image])
        return texts[0], confidences[0]


def main():
    parser = argparse.ArgumentParser(description="Odczyt tablicy: CRNN + greedy CTC")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()

    reader = CRNNReader(args.checkpoint)
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path}: nie udało się wczytać")
            continue
        text, confidence = reader.read(image)
        print(f"{path.name}: {text}  (pewność {confidence:.2f})")


if __name__ == "__main__":
    main()
