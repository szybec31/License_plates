"""Ocena segmentacji bez sieci: na ilu tablicach liczba segmentów zgadza się z długością etykiety.

Zapisuje do experiments/results/segmentation/:
- segmentation_<split>.csv - wynik dla każdego obrazu,
- ok_<split>.png / errors_<split>.png - podgląd ramek na tablicach.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import RESULTS_DIR, load_image, load_split
from cnn_segmentation.segment import segment_plate


OUT_DIR = RESULTS_DIR / "segmentation"


def draw_segmentation(image: np.ndarray, boxes, title: str, ok: bool,
                      cell_w: int = 320, cell_h: int = 110) -> np.ndarray:
    """Obraz z naniesionymi ramkami, przeskalowany do komórki siatki."""
    scale = min((cell_w - 4) / image.shape[1], (cell_h - 24) / image.shape[0])
    vis = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))

    for i, b in enumerate(boxes):
        color = (0, 200, 0) if i % 2 == 0 else (255, 120, 0)
        cv2.rectangle(vis, (round(b.x * scale), round(b.y * scale)),
                      (round(b.x2 * scale), round(b.y2 * scale)), color, 1)

    cell = np.full((cell_h, cell_w, 3), 255, np.uint8)
    cell[:vis.shape[0], :vis.shape[1]] = vis
    cv2.putText(cell, title, (2, cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 140, 0) if ok else (0, 0, 220), 1)
    return cell


def save_grid(cells: list[np.ndarray], path: Path, cols: int = 5):
    if not cells:
        return
    rows = [cells[i:i + cols] for i in range(0, len(cells), cols)]
    rows[-1] += [np.full_like(cells[0], 255)] * (cols - len(rows[-1]))
    cv2.imwrite(str(path), np.vstack([np.hstack(row) for row in rows]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--max-grid", type=int, default=60, help="liczba tablic na podglądzie")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_split(args.split)

    rows, ok_cells, error_cells = [], [], []
    for sample in tqdm(df.itertuples(), total=len(df), desc="Segmentacja"):
        image = load_image(sample.filename)
        result = segment_plate(image)
        found = len(result.boxes)

        rows.append({
            "filename": sample.filename,
            "label": sample.label,
            "expected": sample.length,
            "found": found,
            "variant": result.variant,
        })

        ok = found == sample.length
        cells = ok_cells if ok else error_cells
        if len(cells) < args.max_grid:
            cells.append(draw_segmentation(image, result.boxes,
                                           f"{sample.label}  {found}/{sample.length}  {result.variant}", ok))

    results = pd.DataFrame(rows)
    results.to_csv(OUT_DIR / f"segmentation_{args.split}.csv", index=False)
    save_grid(ok_cells, OUT_DIR / f"ok_{args.split}.png")
    save_grid(error_cells, OUT_DIR / f"errors_{args.split}.png")

    diff = results["found"] - results["expected"]
    print(f"\nZbiór: {args.split}, obrazów: {len(results)}")
    print(f"Liczba segmentów = długość etykiety: {(diff == 0).mean():.1%}")
    print(f"Za mało segmentów:                  {(diff < 0).mean():.1%}")
    print(f"Za dużo segmentów:                  {(diff > 0).mean():.1%}")
    print("\nRóżnica (znalezione - oczekiwane):")
    print(diff.value_counts().sort_index().to_string())
    print("\nWybrany wariant binaryzacji:")
    print(results["variant"].value_counts().to_string())
    print(f"\nWyniki zapisano w {OUT_DIR}")


if __name__ == "__main__":
    main()
