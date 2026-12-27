"""Budowa zbioru pojedynczych znaków z wyników segmentacji.

Etykiety znaków nie są dostępne wprost - przypisujemy je po kolei tylko na tablicach,
na których liczba segmentów równa się długości etykiety (słaba etykietyzacja).

Dodatkowo powstaje klasa "noise": wycinki przesunięte o pół znaku (połówki dwóch sąsiednich
znaków) - przykłady błędnej segmentacji.

Wyniki:
- experiments/data/<zbiór>/chars/<split>/*.png - wycinki 32x32,
- experiments/data/<zbiór>/chars/chars_<split>.csv - indeks (plik, znak, tablica, pozycja),
- experiments/results/<zbiór>/chars/ - siatki do ręcznego przeglądu i statystyki.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import ALPHABET, DATA_DIR, RESULTS_DIR, load_image, load_split
from common.experiments import data_fingerprint
from cnn_segmentation.segment import Box, crop_characters, segment_plate


CHARS_DIR = DATA_DIR / "chars"
FINGERPRINT_PATH = CHARS_DIR / "fingerprint.txt"     # z jakiego podziału danych powstały wycinki
REVIEW_DIR = RESULTS_DIR / "chars"
NOISE = "noise"
CROP_SIZE = 32
SEED = 42


def noise_boxes(boxes: list[Box], image_width: int, rng: random.Random, limit: int) -> list[Box]:
    """Ramki obejmujące połówki dwóch sąsiednich znaków.

    Fragmenty przed pierwszym / za ostatnim znakiem celowo pominięto - często zawierają
    prawdziwe litery (kod kraju na pasku UE), które psułyby klasę noise.
    """
    width = int(np.median([b.w for b in boxes]))
    candidates = []

    for left, right in zip(boxes, boxes[1:]):
        center = (left.x2 + right.x) // 2
        candidates.append(Box(center - width // 2, min(left.y, right.y), width, max(left.h, right.h)))

    rng.shuffle(candidates)
    return [b for b in candidates if b.x >= 0 and b.x2 <= image_width][:limit]


def build_split(split: str, noise_per_plate: int, rng: random.Random) -> pd.DataFrame:
    out_dir = CHARS_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    rows = []
    skipped = 0
    for sample in tqdm(load_split(split).itertuples(), desc=f"Wycinanie znaków ({split})"):
        image = load_image(sample.filename)
        result = segment_plate(image)

        if len(result.boxes) != sample.length:
            skipped += 1
            continue

        dark_text = "_dark" in result.variant
        stem = Path(sample.filename).stem

        crops = crop_characters(image, result.boxes, size=CROP_SIZE, dark_text=dark_text)
        for position, (char, crop) in enumerate(zip(sample.label, crops)):
            name = f"{stem}_{position}.png"
            cv2.imwrite(str(out_dir / name), crop)
            rows.append({"file": f"{split}/{name}", "char": char, "plate": sample.filename,
                         "position": position, "variant": result.variant})

        extra = noise_boxes(result.boxes, image.shape[1], rng, noise_per_plate)
        for k, crop in enumerate(crop_characters(image, extra, size=CROP_SIZE, dark_text=dark_text)):
            name = f"{stem}_noise{k}.png"
            cv2.imwrite(str(out_dir / name), crop)
            rows.append({"file": f"{split}/{name}", "char": NOISE, "plate": sample.filename,
                         "position": -1, "variant": result.variant})

    df = pd.DataFrame(rows)
    df.to_csv(CHARS_DIR / f"chars_{split}.csv", index=False)

    plates = df["plate"].nunique()
    print(f"{split}: {plates} tablic użytych, {skipped} pominiętych (zła liczba segmentów), "
          f"{(df['char'] != NOISE).sum()} znaków, {(df['char'] == NOISE).sum()} wycinków noise")
    return df


def class_grid(df: pd.DataFrame, classes: list[str], per_class: int, rng: random.Random,
               scale: int = 2) -> np.ndarray:
    """Siatka: wiersz na klasę, losowe wycinki, nazwa klasy i liczność po lewej."""
    cell = CROP_SIZE * scale
    label_w = 110
    grid = np.full((len(classes) * cell, label_w + per_class * cell), 255, np.uint8)

    for row, char in enumerate(classes):
        files = df.loc[df["char"] == char, "file"].tolist()
        rng.shuffle(files)
        cv2.putText(grid, f"{char} ({len(files)})", (4, row * cell + cell // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
        for col, file in enumerate(files[:per_class]):
            crop = cv2.imread(str(CHARS_DIR / file), cv2.IMREAD_GRAYSCALE)
            crop = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_NEAREST)
            x = label_w + col * cell
            grid[row * cell:(row + 1) * cell, x:x + cell] = crop

    return grid


def save_review(df: pd.DataFrame, split: str, rng: random.Random):
    """Zapisuje siatki do ręcznego przeglądu poprawności etykiet."""
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    classes = list(ALPHABET) + [NOISE]

    # Przegląd wszystkich klas (po 24 przykłady), podzielony na dwie części dla czytelności
    half = len(classes) // 2
    for part, subset in enumerate([classes[:half], classes[half:]], start=1):
        cv2.imwrite(str(REVIEW_DIR / f"overview_{split}_{part}.png"), class_grid(df, subset, 24, rng))

    # Wszystkie wycinki rzadkich i często mylonych klas
    if split == "train":
        for char in ["0", "O", "1", "I", "8", "B", "U", "Q"]:
            files = df.loc[df["char"] == char, "file"].tolist()
            cols = 20
            rows = [files[i:i + cols] for i in range(0, len(files), cols)]
            grid = np.full((len(rows) * CROP_SIZE * 2, cols * CROP_SIZE * 2), 255, np.uint8)
            for r, row_files in enumerate(rows):
                for c, file in enumerate(row_files):
                    crop = cv2.resize(cv2.imread(str(CHARS_DIR / file), cv2.IMREAD_GRAYSCALE),
                                      (CROP_SIZE * 2, CROP_SIZE * 2), interpolation=cv2.INTER_NEAREST)
                    grid[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = crop
            cv2.imwrite(str(REVIEW_DIR / f"all_{char}.png"), grid)


def save_counts(frames: dict[str, pd.DataFrame]):
    counts = pd.DataFrame({split: df["char"].value_counts() for split, df in frames.items()})
    counts = counts.reindex(list(ALPHABET) + [NOISE]).fillna(0).astype(int)
    counts.to_csv(REVIEW_DIR / "char_counts.csv")
    print("\nNajmniej liczne klasy w zbiorze treningowym:")
    print(counts.drop(NOISE).sort_values("train").head(8).to_string())


def build(splits: list[str], noise_per_plate: int = 1):
    FINGERPRINT_PATH.unlink(missing_ok=True)
    frames = {}
    for split in splits:
        rng = random.Random(SEED)
        frames[split] = build_split(split, noise_per_plate, rng)
        save_review(frames[split], split, rng)

    save_counts(frames)
    if {"train", "val"} <= set(splits):
        FINGERPRINT_PATH.write_text(data_fingerprint(), encoding="utf-8")
    print(f"\nWycinki: {CHARS_DIR}\nPodglądy: {REVIEW_DIR}")


def ensure_chars():
    """Buduje wycinki train i val, jeżeli ich brak albo powstały z innego podziału danych."""
    if not FINGERPRINT_PATH.exists() or FINGERPRINT_PATH.read_text(encoding="utf-8") != data_fingerprint():
        build(["train", "val"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--noise-per-plate", type=int, default=1)
    args = parser.parse_args()
    build(args.splits, args.noise_per_plate)


if __name__ == "__main__":
    main()
