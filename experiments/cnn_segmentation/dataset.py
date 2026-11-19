"""Zbiór pojedynczych znaków dla PyTorch: wczytywanie, augmentacja, ważenie klas.

Uruchomiony jako skrypt zapisuje podgląd augmentacji do experiments/results/chars/augmentation.png.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from common.data import ALPHABET
from cnn_segmentation.build_chars import CHARS_DIR, NOISE


def class_names(with_noise: bool = True) -> list[str]:
    return list(ALPHABET) + ([NOISE] if with_noise else [])


class RandomMorphology(torch.nn.Module):
    """Losowa erozja lub dylatacja - symuluje cieńszą / grubszą czcionkę."""

    def __init__(self, p: float = 0.3):
        super().__init__()
        self.p = p

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() >= self.p:
            return image
        array = image.squeeze(0).numpy()
        kernel = np.ones((2, 2), np.uint8)
        # Znak jest ciemny, więc erozja jasności pogrubia znak, a dylatacja go wyszczupla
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


def build_transforms(train: bool) -> v2.Compose:
    """Transformacje: dla treningu z augmentacją, dla walidacji / testu tylko normalizacja."""
    to_float = [v2.ToDtype(torch.float32, scale=True)]
    normalize = [v2.Normalize(mean=[0.5], std=[0.5])]

    if not train:
        return v2.Compose(to_float + normalize)

    return v2.Compose([
        RandomMorphology(p=0.3),
        v2.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.85, 1.1), shear=(-10, 10, -3, 3),
                        fill=255),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.3, 1.2))], p=0.3),
        *to_float,
        v2.RandomApply([v2.ColorJitter(brightness=0.4, contrast=0.5)], p=0.5),
        AddGaussianNoise(p=0.3),
        *normalize,
    ])


class CharDataset(Dataset):
    """Wycinki znaków 1x32x32 z indeksem z build_chars.py (chars_<split>.csv).

    chars_dir pozwala wskazać inny zbiór wycinków o tym samym formacie, np. data/chars_aligned
    z align_chars.py (etap 3).
    """

    def __init__(self, split: str, train: bool = False, with_noise: bool = True,
                 chars_dir: Path = CHARS_DIR):
        index = pd.read_csv(chars_dir / f"chars_{split}.csv", dtype={"char": str})
        if not with_noise:
            index = index[index["char"] != NOISE]

        self.classes = class_names(with_noise)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.index = index.reset_index(drop=True)
        self.targets = self.index["char"].map(self.class_to_idx).to_numpy()
        self.transform = build_transforms(train)

        # Wycinki są małe, więc cały zbiór trzymamy w pamięci
        self.chars_dir = chars_dir
        self.images = [
            torch.from_numpy(cv2.imread(str(chars_dir / f), cv2.IMREAD_GRAYSCALE)).unsqueeze(0)
            for f in self.index["file"]
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.targets[i])

    def class_counts(self) -> np.ndarray:
        return np.bincount(self.targets, minlength=len(self.classes))

    def class_weights(self, power: float = 0.5) -> torch.Tensor:
        """Wagi klas do funkcji straty: (średnia liczność / liczność) ^ power.

        power=0.5 łagodzi wagi, żeby bardzo rzadkie klasy (U, O) nie dominowały treningu.
        """
        counts = np.maximum(self.class_counts(), 1)
        weights = (counts.mean() / counts) ** power
        return torch.tensor(weights, dtype=torch.float32)

    def balanced_sampler(self, power: float = 0.5) -> WeightedRandomSampler:
        """Sampler losujący rzadkie klasy częściej (alternatywa dla wag w funkcji straty)."""
        sample_weights = self.class_weights(power).numpy()[self.targets]
        return WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double),
                                     num_samples=len(self), replacement=True)


def save_augmentation_preview(samples: int = 12, variants: int = 10, scale: int = 2):
    """Siatka: pierwsza kolumna to oryginał, kolejne to losowe augmentacje."""
    from common.data import RESULTS_DIR

    torch.manual_seed(0)
    original = CharDataset("train", train=False)
    augmented = CharDataset("train", train=True)
    indices = torch.randperm(len(original))[:samples].tolist()

    def to_image(tensor):
        array = ((tensor.squeeze(0) * 0.5 + 0.5).clamp(0, 1) * 255).byte().numpy()
        return cv2.resize(array, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    rows = []
    for i in indices:
        cells = [to_image(original[i][0])] + [to_image(augmented[i][0]) for _ in range(variants)]
        cells.insert(1, np.full_like(cells[0][:, :8], 255))   # odstęp za oryginałem
        rows.append(np.hstack(cells))

    path = RESULTS_DIR / "chars" / "augmentation.png"
    cv2.imwrite(str(path), np.vstack(rows))
    print(f"Podgląd augmentacji: {path}")


if __name__ == "__main__":
    for split in ["train", "val"]:
        ds = CharDataset(split)
        image, target = ds[0]
        print(f"{split}: {len(ds)} wycinków, {len(ds.classes)} klas, tensor {tuple(image.shape)}, "
              f"min. liczność klasy: {ds.class_counts().min()}")
    save_augmentation_preview()
