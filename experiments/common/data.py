from pathlib import Path
import re

import cv2
import pandas as pd


# Ścieżki liczone względem repozytorium, niezależnie od katalogu uruchomienia
ROOT_DIR = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT_DIR / "dataset"
SPLITS_DIR = ROOT_DIR / "experiments" / "splits"
RESULTS_DIR = ROOT_DIR / "experiments" / "results"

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

    for path in sorted(dataset_dir.iterdir()):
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
        raise FileNotFoundError(f"Brak pliku {path}, uruchom najpierw make_split.py")
    return pd.read_csv(path, dtype={"label": str})


def load_image(filename: str, grayscale: bool = False):
    """Wczytuje obraz z katalogu datasetu jako tablicę BGR (lub w skali szarości)."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(DATASET_DIR / filename), flag)
    if image is None:
        raise IOError(f"Nie udało się wczytać {filename}")
    return image
