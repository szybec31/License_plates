"""Uzgadnianie etykiet znaków przy pomocy wytrenowanego CNN (etap 3, "pętla EM").

Problem słabej etykietyzacji z etapu 2: build_chars.py przypisuje znaki po kolei, jeżeli wariant
wybrany przez group_score ma tyle ramek, ile znaków ma etykieta. Zdarza się jednak, że liczba się
zgadza, a ramki są złe (np. litera kraju z paska UE zamiast ostatniego znaku) - wtedy WSZYSTKIE
etykiety tablicy są przesunięte o jeden. Takie wycinki uczą sieć błędów.

Rozwiązanie: znamy etykietę tablicy treningowej, więc spośród wszystkich 16 wariantów segmentacji
z poprawną liczbą ramek wybieramy ten, w którym CNN uznaje etykietę za najbardziej prawdopodobną:

    dopasowanie(wariant) = średnia po pozycjach i z log p(etykieta[i] | wycinek i)

Dopuszczamy też warianty z 1-2 ramkami NADMIAROWYMI (herb, naklejka, separator, które przeszły
przez filtry segmentacji). Wtedy etykietę dopasowujemy do ramek jako podciąg (programowanie
dynamiczne, kolejność zachowana), a niedopasowane ramki zapisujemy jako przykłady klasy "noise".
Dzięki temu sieć uczy się, że herb to nie litera. Każda nadmiarowa ramka kosztuje EXTRA_PENALTY,
żeby przy podobnym dopasowaniu wygrywał wariant z dokładną liczbą ramek.

Tablica trafia do zbioru tylko, gdy najlepsze dopasowanie przekracza próg (--min-prob, liczony
jako średnia geometryczna prawdopodobieństw). Efekty:
- więcej tablic (wariant nie musi być tym wybranym przez heurystykę - wyrocznia segmentacji to 89%),
- mniej złych etykiet (przesunięte przypisanie ma bardzo niskie dopasowanie i przegrywa / odpada).

Wynik w tym samym formacie co build_chars.py: experiments/data/chars_aligned/
Podglądy: experiments/results/cnn/alignment/

Typowe użycie (dwie rundy):
    python experiments/cnn_segmentation/train.py --name round0                      # na chars
    python experiments/cnn_segmentation/align_chars.py --checkpoint experiments/checkpoints/cnn/round0.pt
    python experiments/cnn_segmentation/train.py --name round1 --data chars_aligned
    python experiments/cnn_segmentation/align_chars.py --checkpoint experiments/checkpoints/cnn/round1.pt
    python experiments/cnn_segmentation/train.py --name final --data chars_aligned
"""
import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import RESULTS_DIR, load_image, load_split
from cnn_segmentation.build_chars import CHARS_DIR, CROP_SIZE, NOISE, SEED, noise_boxes
from cnn_segmentation.evaluate_segmentation import draw_segmentation, save_grid
from cnn_segmentation.predict import PlateReader
from cnn_segmentation.segment import crop_characters


ALIGNED_DIR = CHARS_DIR.parent / "chars_aligned"
REVIEW_DIR = RESULTS_DIR / "cnn" / "alignment"
MAX_EXTRA = 2            # ile nadmiarowych ramek dopuszczamy
EXTRA_PENALTY = 0.05     # kara (w skali średniego log p) za każdą nadmiarową ramkę


def label_fit(variant, label: str, class_to_idx: dict) -> tuple[float, list[int]]:
    """Najlepsze dopasowanie etykiety do ramek wariantu jako podciągu.

    Zwraca (średni log p(etykieta[i] | dopasowana ramka) - kara za nadmiarowe ramki,
            indeksy ramek dopasowanych do kolejnych znaków etykiety).
    (-inf, []) gdy ramek jest za mało lub o więcej niż MAX_EXTRA za dużo.
    """
    m, n = len(variant.segmentation.boxes), len(label)
    if not n <= m <= n + MAX_EXTRA:
        return -math.inf, []

    # logp[j, i] = log p(znak i etykiety | ramka j)
    logp = np.log(variant.probs[:, [class_to_idx[c] for c in label]] + 1e-9)

    # dp[j][i] = najlepsza suma przy dopasowaniu pierwszych i znaków do pierwszych j ramek
    dp = np.full((m + 1, n + 1), -np.inf)
    dp[:, 0] = 0.0
    take = np.zeros((m + 1, n + 1), dtype=bool)
    for j in range(1, m + 1):
        for i in range(1, min(j, n) + 1):
            skip, match = dp[j - 1, i], dp[j - 1, i - 1] + logp[j - 1, i - 1]
            dp[j, i], take[j, i] = (match, True) if match >= skip else (skip, False)

    matched, j, i = [], m, n
    while i > 0:
        if take[j, i]:
            matched.append(j - 1)
            i -= 1
        j -= 1
    return float(dp[m, n] / n - EXTRA_PENALTY * (m - n)), matched[::-1]


def align_split(reader: PlateReader, split: str, min_prob: float, noise_per_plate: int) -> pd.DataFrame:
    out_dir = ALIGNED_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    class_to_idx = {c: i for i, c in enumerate(reader.classes)}
    threshold = math.log(min_prob)
    rng = random.Random(SEED)

    rows, plates, previews = [], [], {"zmieniony": [], "odrzucony": []}
    for sample in tqdm(load_split(split).itertuples(), desc=f"Uzgadnianie ({split})"):
        image = load_image(sample.filename)
        variants = reader.read_variants(image)
        heuristic = max(variants, key=lambda v: v.segmentation.score)
        fits = [label_fit(v, sample.label, class_to_idx) for v in variants]
        best_i = int(np.argmax([f for f, _ in fits]))
        best, (fit, matched) = variants[best_i], fits[best_i]

        # Czy w etapie 2 (build_chars) ta tablica była użyta i z tym samym przypisaniem?
        same_as_stage2 = (len(heuristic.segmentation.boxes) == sample.length
                          and heuristic.segmentation.boxes == best.segmentation.boxes)
        status = "odrzucony" if fit < threshold else ("bez zmian" if same_as_stage2 else "zmieniony")
        plates.append({"plate": sample.filename, "label": sample.label, "status": status,
                       "extra_boxes": len(best.segmentation.boxes) - sample.length if matched else None,
                       "fit_prob": math.exp(fit) if fit > -math.inf else 0.0,
                       "variant": best.segmentation.variant, "heuristic_variant": heuristic.segmentation.variant,
                       "used_in_stage2": len(heuristic.segmentation.boxes) == sample.length})

        if status in previews and len(previews[status]) < 60:
            shown = best if fit > -math.inf else heuristic
            previews[status].append(draw_segmentation(
                image, shown.segmentation.boxes,
                f"{sample.label} p={plates[-1]['fit_prob']:.2f} {shown.segmentation.variant}",
                status != "odrzucony"))
        if status == "odrzucony":
            continue

        all_boxes = best.segmentation.boxes
        boxes = [all_boxes[j] for j in matched]
        extra_boxes = [b for j, b in enumerate(all_boxes) if j not in matched]
        dark_text = "_dark" in best.segmentation.variant
        stem = Path(sample.filename).stem
        for position, (char, crop) in enumerate(zip(sample.label,
                                                    crop_characters(image, boxes, CROP_SIZE, dark_text=dark_text))):
            name = f"{stem}_{position}.png"
            cv2.imwrite(str(out_dir / name), crop)
            rows.append({"file": f"{split}/{name}", "char": char, "plate": sample.filename,
                         "position": position, "variant": best.segmentation.variant})

        # noise: połówki sąsiednich znaków (jak w build_chars) + ramki nadmiarowe (herby, naklejki)
        extra = noise_boxes(boxes, image.shape[1], rng, noise_per_plate) + extra_boxes
        for k, crop in enumerate(crop_characters(image, extra, CROP_SIZE, dark_text=dark_text)):
            name = f"{stem}_noise{k}.png"
            cv2.imwrite(str(out_dir / name), crop)
            rows.append({"file": f"{split}/{name}", "char": NOISE, "plate": sample.filename,
                         "position": -1, "variant": best.segmentation.variant})

    df = pd.DataFrame(rows)
    df.to_csv(ALIGNED_DIR / f"chars_{split}.csv", index=False)

    plates = pd.DataFrame(plates)
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    plates.to_csv(REVIEW_DIR / f"plates_{split}.csv", index=False)
    for status, cells in previews.items():
        save_grid(cells, REVIEW_DIR / f"{status}_{split}.png")

    counts = plates["status"].value_counts()
    used_before = int(plates["used_in_stage2"].sum())
    stage2_rejected = int((plates["used_in_stage2"] & (plates["status"] == "odrzucony")).sum())
    print(f"\n{split}: tablic {len(plates)} | etap 2 (build_chars): {used_before} użytych | "
          f"po uzgodnieniu: {len(plates) - counts.get('odrzucony', 0)} użytych "
          f"(bez zmian {counts.get('bez zmian', 0)}, zmieniony wariant {counts.get('zmieniony', 0)}, "
          f"odrzuconych {counts.get('odrzucony', 0)}, w tym {stage2_rejected} używanych w etapie 2)")
    used = plates[plates["status"] != "odrzucony"]
    print(f"   znaków {(df['char'] != NOISE).sum()}, noise {(df['char'] == NOISE).sum()} "
          f"(w tym {int(used['extra_boxes'].sum())} nadmiarowych ramek z "
          f"{int((used['extra_boxes'] > 0).sum())} tablic)")
    return df


def main():
    parser = argparse.ArgumentParser(description="Uzgadnianie etykiet znaków przy pomocy CNN")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--min-prob", type=float, default=0.3,
                        help="minimalna średnia geometryczna p(etykieta) w tablicy")
    parser.add_argument("--noise-per-plate", type=int, default=1)
    args = parser.parse_args()

    reader = PlateReader(args.checkpoint, device="cpu")
    frames = {split: align_split(reader, split, args.min_prob, args.noise_per_plate) for split in args.splits}

    counts = pd.DataFrame({s: df["char"].value_counts() for s, df in frames.items()}).fillna(0).astype(int)
    counts.to_csv(REVIEW_DIR / "char_counts.csv")
    print("\nNajmniej liczne klasy (train):")
    print(counts.drop(NOISE, errors="ignore").sort_values(args.splits[0]).head(8).to_string())


if __name__ == "__main__":
    main()
