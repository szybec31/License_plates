"""Tworzy stały podział na train / val / test wspólny dla wszystkich eksperymentów.

Podział odbywa się po etykiecie, a nie po pliku, żeby zdjęcia tej samej tablicy
(np. B121PHD i B121PHD_1) nie trafiły do różnych zbiorów.

- dataset_old: losowy podział ze stratyfikacją po długości etykiety (ziarno SEED),
- dataset (poprawione etykiety): podział PRZENIESIONY z dataset_old - to samo zdjęcie trafia do tego
  samego zbioru, więc różnica wyników wynika z poprawy etykiet, a nie z innego losowania. Zdjęcia
  dopasowywane są po pikselach. Jeżeli po poprawie tablica ma zdjęcia w kilku zbiorach, wszystkie
  trafiają do train (inaczej byłby przeciek).

    python experiments/make_split.py --dataset dataset_old      # najpierw stary zbiór
    python experiments/make_split.py --dataset dataset

Wyniki: experiments/splits/<zbiór>/{train,val,test}.csv, a dla dataset także mapping.csv
(nazwa pliku w obu zbiorach, potrzebna w compare_datasets.py).
"""
import hashlib
from pathlib import Path

import cv2
import pandas as pd
from sklearn.model_selection import train_test_split

from common.data import DATASET_NAME, ROOT_DIR, SPLITS_DIR, SPLITS_ROOT, list_samples


SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15
SPLIT_NAMES = ["train", "val", "test"]

# Zdjęcia, których treść zmieniono przy poprawie zbioru (przycięcie) - nie da się ich dopasować po pikselach
CHANGED_IMAGES = {"CX471.jpg": "CX471YT.jpg"}


def length_bucket(length: int) -> str:
    """Grupa długości etykiety używana do stratyfikacji."""
    if length <= 6:
        return "<=6"
    if length == 7:
        return "7"
    return ">=8"


def random_split(df: pd.DataFrame) -> pd.Series:
    """Losowy podział po unikalnych tablicach. Zwraca nazwę zbioru dla każdego wiersza df."""
    labels = df.drop_duplicates("label")[["label", "length"]]
    strata = labels["length"].map(length_bucket)

    train_labels, rest_labels = train_test_split(
        labels["label"],
        test_size=VAL_SIZE + TEST_SIZE,
        stratify=strata,
        random_state=SEED,
    )
    val_labels, test_labels = train_test_split(
        rest_labels,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=strata.loc[rest_labels.index],
        random_state=SEED,
    )
    split_of = {label: name for name, part in zip(SPLIT_NAMES, [train_labels, val_labels, test_labels])
                for label in part}
    return df["label"].map(split_of)


def pixel_hash(path: Path) -> str:
    image = cv2.imread(str(path))
    if image is None:
        raise IOError(f"Nie udało się wczytać {path}")
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def transferred_split(df: pd.DataFrame) -> pd.DataFrame:
    """Podział przeniesiony z dataset_old. Zwraca df z kolumnami old_filename i split."""
    old_dir, old_splits = ROOT_DIR / "dataset_old", SPLITS_ROOT / "dataset_old"
    if not (old_splits / "train.csv").exists():
        raise SystemExit("Najpierw utwórz podział starego zbioru: python experiments/make_split.py --dataset dataset_old")

    old_split = {f: name for name in SPLIT_NAMES
                 for f in pd.read_csv(old_splits / f"{name}.csv", dtype=str)["filename"]}
    old_by_hash = {pixel_hash(old_dir / f): f for f in old_split}

    df = df.copy()
    df["old_filename"] = [old_by_hash.get(pixel_hash(ROOT_DIR / "dataset" / f), CHANGED_IMAGES.get(f))
                          for f in df["filename"]]
    df["split"] = df["old_filename"].map(old_split)

    unmatched = df[df["split"].isna()]["filename"].tolist()
    if unmatched:
        print(f"UWAGA: brak odpowiednika w dataset_old (dodane do train): {unmatched}")
        df["split"] = df["split"].fillna("train")

    spread = df.groupby("label")["split"].nunique()
    for label in spread[spread > 1].index:
        group = df["label"] == label
        moved = df[group & (df["split"] != "train")]
        print(f"Tablica {label} była w kilku zbiorach - do train: "
              f"{[f'{r.filename} ({r.split})' for r in moved.itertuples()]}")
        df.loc[group, "split"] = "train"

    removed = sorted(set(old_split) - set(df["old_filename"].dropna()))
    print(f"Obrazy z dataset_old nieobecne w dataset: {removed}")
    return df


def main():
    df = list_samples()
    columns = list(df.columns)

    if DATASET_NAME == "dataset_old":
        df["split"] = random_split(df)
    else:
        df = transferred_split(df)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    if "old_filename" in df:
        df[["filename", "old_filename", "label", "split"]].to_csv(SPLITS_DIR / "mapping.csv", index=False)

    print(f"Zbiór: {DATASET_NAME}")
    for name in SPLIT_NAMES:
        split = df[df["split"] == name][columns]
        split.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        print(f"{name:>5}: {len(split):4d} obrazów, {split['label'].nunique():4d} tablic, "
              f"{split['length'].sum():5d} znaków")

    if (df.groupby("label")["split"].nunique() > 1).any():
        raise SystemExit("BŁĄD: ta sama tablica w kilku zbiorach")


if __name__ == "__main__":
    main()
