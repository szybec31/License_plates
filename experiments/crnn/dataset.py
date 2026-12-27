"""Zbiór całych tablic dla CRNN (etap 4): wczytywanie, skalowanie, augmentacja, kodowanie etykiet.

W przeciwieństwie do etapu 3 nie potrzebujemy etykiet pojedynczych znaków ani segmentacji -
wejściem jest cała tablica przeskalowana do IMG_HEIGHT x IMG_WIDTH, a celem tekst z nazwy pliku.

Uruchomiony jako skrypt zapisuje podgląd augmentacji do experiments/results/crnn/augmentation.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from common.data import ALPHABET, load_image, load_split


IMG_HEIGHT = 32
IMG_WIDTH = 128

# Klasa 0 to "blank" CTC, znaki alfabetu mają indeksy 1..36
BLANK = 0
NUM_CLASSES = len(ALPHABET) + 1
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}


def encode(text: str) -> list[int]:
    return [CHAR_TO_IDX[c] for c in text]


def preprocess(image_bgr_or_gray: np.ndarray, height: int = IMG_HEIGHT, width: int = IMG_WIDTH,
               pad: float = 0.0) -> np.ndarray:
    """Skala szarości + skalowanie całej tablicy do height x width (bez zachowania proporcji).

    Tablice mają różne proporcje (1- i 2-rzędowe, różne kadry), ale CNN+LSTM dobrze znosi
    rozciągnięcie, a stały rozmiar upraszcza batchowanie.

    pad - margines dodawany z lewej i prawej (ułamek szerokości, powielenie brzegu) przed skalowaniem:
    przy ciasnych kadrach skrajne znaki dotykają krawędzi i są gubione (także przez augmentację).
    """
    gray = image_bgr_or_gray if image_bgr_or_gray.ndim == 2 else cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    if pad > 0:
        margin = round(pad * gray.shape[1])
        gray = cv2.copyMakeBorder(gray, 0, 0, margin, margin, cv2.BORDER_REPLICATE)
    interpolation = cv2.INTER_AREA if gray.shape[1] > width else cv2.INTER_CUBIC
    return cv2.resize(gray, (width, height), interpolation=interpolation)


class RandomMorphology(torch.nn.Module):
    """Losowa erozja lub dylatacja - cieńsza / grubsza czcionka."""

    def __init__(self, p: float = 0.2):
        super().__init__()
        self.p = p

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.p:
            return image
        array = image.squeeze(0).numpy()
        kernel = np.ones((2, 2), np.uint8)
        array = cv2.erode(array, kernel) if torch.rand(1).item() < 0.5 else cv2.dilate(array, kernel)
        return torch.from_numpy(array).unsqueeze(0)


class AddGaussianNoise(torch.nn.Module):
    def __init__(self, p: float = 0.3, std: float = 0.05):
        super().__init__()
        self.p, self.std = p, std

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.p:
            return image
        return (image + torch.randn_like(image) * self.std).clamp(0, 1)


class RandomInvert(torch.nn.Module):
    """Odwrócenie jasności - część tablic ma jasne znaki na ciemnym tle."""

    def __init__(self, p: float = 0.1):
        super().__init__()
        self.p = p

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return 1 - image if torch.rand(1).item() < self.p else image


AUGMENTATION_KINDS = ("full", "geometric", "photometric")


def build_transforms(train: bool, kind: str = "full") -> v2.Compose:
    """Przekształcenia geometryczne tylko "w małej skali" - nie wolno np. odbijać w poziomie
    ani mocno przycinać, bo zmieniłoby to tekst tablicy.

    kind - do ablacji: "full" (wszystko), "geometric" (perspektywa, afiniczne) albo
    "photometric" (grubość znaków, rozmycie, jasność / kontrast, odwrócenie, szum).
    """
    if kind not in AUGMENTATION_KINDS:
        raise ValueError(f"Nieznany rodzaj augmentacji: {kind}")
    to_float = [v2.ToDtype(torch.float32, scale=True)]
    normalize = [v2.Normalize(mean=[0.5], std=[0.5])]

    if not train:
        return v2.Compose(to_float + normalize)

    geometric = [
        v2.RandomApply([v2.RandomPerspective(distortion_scale=0.15, p=1.0, fill=128)], p=0.3),
        v2.RandomAffine(degrees=4, translate=(0.03, 0.08), scale=(0.9, 1.05), shear=(-8, 8, -2, 2), fill=128),
    ] if kind != "photometric" else []
    photometric = kind != "geometric"

    return v2.Compose([
        *([RandomMorphology(p=0.2)] if photometric else []),
        *geometric,
        *([v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.3, 1.2))], p=0.3)] if photometric else []),
        *to_float,
        *([v2.RandomApply([v2.ColorJitter(brightness=0.4, contrast=0.5)], p=0.6),
           RandomInvert(p=0.1),
           AddGaussianNoise(p=0.3)] if photometric else []),
        *normalize,
    ])


class PlateDataset(Dataset):
    """Całe tablice z podziału make_split.py jako tensory 1 x height x width.

    Obrazy są małe, więc po przeskalowaniu cały zbiór trzymamy w pamięci.
    """

    def __init__(self, split: str, train: bool = False, height: int = IMG_HEIGHT, width: int = IMG_WIDTH,
                 pad: float = 0.0, aug_kind: str = "full", fraction: float = 1.0, seed: int = 42):
        self.split = split
        self.samples = load_split(split).reset_index(drop=True)
        if fraction < 1.0:
            # Losowa część TABLIC (wszystkie zdjęcia wybranej tablicy) - eksperyment z wielkością zbioru
            plates = self.samples["label"].unique()
            keep = np.random.default_rng(seed).permutation(len(plates))[:max(1, round(fraction * len(plates)))]
            self.samples = self.samples[self.samples["label"].isin(plates[keep])].reset_index(drop=True)
        self.labels = self.samples["label"].tolist()
        self.transform = build_transforms(train, aug_kind)
        # Wczytanie w kolorze i konwersja w preprocess() - dokładnie tak samo jak przy odczycie
        # (predict.py / backend dostają kolorowe obrazy). IMREAD_GRAYSCALE daje nieco inne piksele.
        self.images = [
            torch.from_numpy(preprocess(load_image(f), height, width, pad)).unsqueeze(0)
            for f in self.samples["filename"]
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.labels[i]


def collate(batch):
    """Batch dla CTCLoss: obrazy B x 1 x H x W, sklejone cele, długości celów, teksty."""
    images, texts = zip(*batch)
    targets = torch.tensor([idx for t in texts for idx in encode(t)], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in texts], dtype=torch.long)
    return torch.stack(images), targets, target_lengths, list(texts)


def save_augmentation_preview(samples: int = 10, variants: int = 5):
    """Siatka: pierwsza kolumna to oryginał, kolejne to losowe augmentacje."""
    from common.data import RESULTS_DIR

    torch.manual_seed(0)
    original = PlateDataset("train", train=False)
    augmented = PlateDataset("train", train=True)
    augmented.images = original.images          # bez ponownego wczytywania obrazów
    indices = torch.randperm(len(original))[:samples].tolist()

    def to_image(tensor):
        return ((tensor.squeeze(0) * 0.5 + 0.5).clamp(0, 1) * 255).byte().numpy()

    rows = []
    for i in indices:
        cells = [to_image(original[i][0])] + [to_image(augmented[i][0]) for _ in range(variants)]
        cells.insert(1, np.full_like(cells[0][:, :8], 255))
        row = np.hstack(cells)
        rows += [row, np.full_like(row[:4], 255)]

    out = RESULTS_DIR / "crnn" / "augmentation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid = np.vstack(rows)
    cv2.imwrite(str(out), cv2.resize(grid, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print(f"Podgląd augmentacji: {out}")


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        ds = PlateDataset(split)
        lengths = [len(t) for t in ds.labels]
        print(f"{split}: {len(ds)} tablic, tensor {tuple(ds[0][0].shape)}, "
              f"długość etykiety {min(lengths)}-{max(lengths)}")
    save_augmentation_preview()
