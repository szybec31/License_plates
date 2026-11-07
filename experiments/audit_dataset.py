"""Analiza zbioru danych: rozmiary obrazów, długości etykiet, rozkład znaków.

Wykresy zapisywane są do experiments/results/audit/.
"""
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import ALPHABET, EXCLUDED, RESULTS_DIR, SPLITS_DIR, list_samples, load_image, load_split


OUT_DIR = RESULTS_DIR / "audit"


def char_counts(labels) -> pd.Series:
    """Liczba wystąpień każdego znaku alfabetu w podanych etykietach."""
    counts = Counter("".join(labels))
    return pd.Series({c: counts.get(c, 0) for c in ALPHABET})


def add_image_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje wysokość, szerokość, proporcje i jasność obrazów."""
    stats = []

    for filename in tqdm(df["filename"], desc="Analiza obrazów"):
        gray = load_image(filename, grayscale=True)
        stats.append({
            "height": gray.shape[0],
            "width": gray.shape[1],
            "brightness": gray.mean(),
            "contrast": gray.std(),
        })

    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(stats)], axis=1)
    df["aspect_ratio"] = df["width"] / df["height"]
    return df


def plot_image_stats(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    axes[0, 0].hist(df["height"].clip(upper=300), bins=40)
    axes[0, 0].set_title("Wysokość obrazu [px] (obcięta do 300)")

    axes[0, 1].hist(df["aspect_ratio"], bins=40)
    axes[0, 1].set_title("Proporcje szerokość / wysokość")

    axes[1, 0].hist(df["brightness"], bins=40)
    axes[1, 0].set_title("Średnia jasność (skala szarości)")

    axes[1, 1].hist(df["contrast"], bins=40)
    axes[1, 1].set_title("Kontrast (odchylenie standardowe jasności)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "image_stats.png", dpi=120)
    plt.close(fig)


def plot_labels(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 3]})

    lengths = df["length"].value_counts().sort_index()
    axes[0].bar(lengths.index.astype(str), lengths.values)
    axes[0].set_title("Długość etykiety")

    counts = char_counts(df["label"])
    axes[1].bar(counts.index, counts.values)
    axes[1].set_title("Liczba wystąpień znaków (wszystkie obrazy)")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "label_stats.png", dpi=120)
    plt.close(fig)


def split_summary():
    """Porównanie podziałów: rozmiary i pokrycie znaków."""
    if not (SPLITS_DIR / "train.csv").exists():
        print("\nBrak podziału - uruchom make_split.py, aby zobaczyć statystyki podziałów.")
        return

    splits = {name: load_split(name) for name in ["train", "val", "test"]}
    counts = pd.DataFrame({name: char_counts(split["label"]) for name, split in splits.items()})

    print("\nPodziały:")
    for name, split in splits.items():
        lengths = split["length"].value_counts(normalize=True).sort_index().round(2).to_dict()
        print(f"  {name:>5}: {len(split)} obrazów, długości: {lengths}")

    print("\nZnaki z najmniejszą liczbą wystąpień w zbiorze treningowym:")
    print(counts.sort_values("train").head(8).to_string())

    missing = counts[(counts == 0).any(axis=1)]
    if not missing.empty:
        print("\nZnaki nieobecne w którymś podziale:")
        print(missing.to_string())

    ax = counts.plot.bar(figsize=(14, 4), width=0.8)
    ax.set_title("Liczba wystąpień znaków w podziałach")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "split_char_counts.png", dpi=120)
    plt.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = add_image_stats(list_samples())
    df.drop(columns=["label"]).to_csv(OUT_DIR / "image_stats.csv", index=False)

    print(f"\nObrazy: {len(df)} (wykluczone: {len(EXCLUDED)})")
    print(f"Unikalne tablice: {df['label'].nunique()}, "
          f"tablice z kilkoma zdjęciami: {(df['label'].value_counts() > 1).sum()}")
    print(f"Łączna liczba znaków: {df['length'].sum()}")

    print("\nRozmiary obrazów (percentyle 0/5/50/95/100):")
    for column in ["height", "width", "aspect_ratio", "brightness", "contrast"]:
        print(f"  {column:>12}: {np.percentile(df[column], [0, 5, 50, 95, 100]).round(1)}")

    print("\nDługości etykiet:")
    print(df["length"].value_counts().sort_index().to_string())

    counts = char_counts(df["label"]).sort_values()
    print("\nNajrzadsze znaki:", counts.head(8).to_dict())
    print("Najczęstsze znaki:", counts.tail(5).to_dict())

    print("\nNajmniejsze obrazy:")
    print(df.nsmallest(5, "height")[["filename", "height", "width"]].to_string(index=False))
    print("\nNajciemniejsze / najmniej kontrastowe obrazy:")
    print(df.nsmallest(8, "contrast")[["filename", "brightness", "contrast"]].round(1).to_string(index=False))

    plot_image_stats(df)
    plot_labels(df)
    split_summary()

    print(f"\nWykresy zapisano w {OUT_DIR}")


if __name__ == "__main__":
    main()
