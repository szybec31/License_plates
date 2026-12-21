"""Wspólne wczytywanie danych i ścieżki. Każdy skrypt przyjmuje opcję --dataset dataset | dataset_old.

Podziały, wycinki znaków, checkpointy i wyniki każdego zbioru leżą w osobnych katalogach:
experiments/{splits,data,checkpoints,results}/<zbiór>/.
"""
from pathlib import Path
import os
import re
import sys

import cv2
import pandas as pd


# Ścieżki liczone względem repozytorium, niezależnie od katalogu uruchomienia
ROOT_DIR = Path(__file__).resolve().parents[2]

DATASETS = ("dataset", "dataset_old")      # poprawione etykiety / oryginalne etykiety


def _selected_dataset() -> str:
    """Zbiór z opcji --dataset albo zmiennej środowiskowej PLATE_DATASET (domyślnie "dataset").

    Ścieżki są stałymi modułów, więc wybór musi zapaść przy imporcie, przed argparse poszczególnych
    skryptów. Opcja jest usuwana z sys.argv, dzięki czemu skrypty nie muszą jej deklarować.
    """
    name = os.environ.get("PLATE_DATASET", DATASETS[0])
    for i, arg in enumerate(sys.argv):
        if arg == "--dataset":
            if i + 1 >= len(sys.argv):
                raise SystemExit(f"--dataset wymaga nazwy zbioru: {', '.join(DATASETS)}")
            name = sys.argv[i + 1]
            del sys.argv[i:i + 2]
            break
        if arg.startswith("--dataset="):
            name = arg.split("=", 1)[1]
            del sys.argv[i]
            break
    if name not in DATASETS:
        raise SystemExit(f"Nieznany zbiór '{name}', dostępne: {', '.join(DATASETS)}")
    return name


DATASET_NAME = _selected_dataset()
DATASET_DIR = ROOT_DIR / DATASET_NAME
SPLITS_ROOT = ROOT_DIR / "experiments" / "splits"
RESULTS_ROOT = ROOT_DIR / "experiments" / "results"
SPLITS_DIR = SPLITS_ROOT / DATASET_NAME
RESULTS_DIR = RESULTS_ROOT / DATASET_NAME
CHECKPOINTS_DIR = ROOT_DIR / "experiments" / "checkpoints" / DATASET_NAME
DATA_DIR = ROOT_DIR / "experiments" / "data" / DATASET_NAME

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Wszystkie znaki występujące w etykietach
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Pliki wykluczone z eksperymentów (nazwa pliku -> powód)
EXCLUDED = {
    "PH20CNP.png": "cała scena nocna 1280x720, tablica niewycięta",
    "SB90TZI.png": "cała scena nocna 1280x720, tablica niewycięta",
    "TR05RBG.png": "cała scena nocna 1280x720, tablica niewycięta",
}


def parse_label(stem: str) -> tuple[str, int]:
    """Zwraca etykietę bez sufiksu _1, _2 itd. oraz numer sufiksu (0 gdy brak)."""
    match = re.search(r"_(\d+)$", stem)
    suffix = int(match.group(1)) if match else 0
    return re.sub(r"_\d+$", "", stem), suffix


def list_samples(dataset_dir: Path = DATASET_DIR, include_excluded: bool = False) -> pd.DataFrame:
    """Zwraca listę próbek (ścieżka, nazwa pliku, etykieta, sufiks) bez wczytywania obrazów."""
    rows = []

    # Jawny klucz: domyślne sortowanie ścieżek jest inne w Windows i Linux, a od kolejności zależy podział
    for path in sorted(dataset_dir.iterdir(), key=lambda p: p.name.lower()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not include_excluded and path.name in EXCLUDED:
            continue

        label, suffix = parse_label(path.stem)
        rows.append({
            "filename": path.name,
            "label": label,
            "suffix": suffix,
            "length": len(label),
        })

    df = pd.DataFrame(rows, columns=["filename", "label", "suffix", "length"])

    invalid = df[~df["label"].str.fullmatch(f"[{ALPHABET}]+")]
    if not invalid.empty:
        raise ValueError(f"Etykiety ze znakami spoza alfabetu: {invalid['label'].tolist()}")

    return df


def load_split(name: str) -> pd.DataFrame:
    """Wczytuje podział train / val / test zapisany przez make_split.py."""
    path = SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku {path}, uruchom najpierw make_split.py --dataset {DATASET_NAME}")
    return pd.read_csv(path, dtype={"label": str})


def load_image(filename: str, grayscale: bool = False):
    """Wczytuje obraz z katalogu datasetu jako tablicę BGR (lub w skali szarości)."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(DATASET_DIR / filename), flag)
    if image is None:
        raise IOError(f"Nie udało się wczytać {filename}")
    return image
