"""Ewaluacja CRNN (etap 4) metrykami z etapu 0 (common/metrics.py) na wybranym podziale.

Wyniki: experiments/results/crnn/<nazwa checkpointu>/
    predictions_<split>.csv - odczyt każdej tablicy (etykieta, predykcja, pewność, odległość edycyjna),
    summary_<split>.json    - metryki: dokładność tablic, CER, dokładność długości, pomyłki znaków,
    errors_<split>.png      - błędnie odczytane tablice (etykieta > predykcja).

Jeśli istnieje experiments/results/cnn/final/summary_<split>.json (evaluate.py z etapu 3),
wypisywane jest porównanie z CNN + segmentacją na tym samym podziale.

Przykłady:
    python experiments/crnn/evaluate.py --split val
    python experiments/crnn/evaluate.py --split test
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pandas as pd

from common.data import RESULTS_DIR, load_image, load_split
from common.metrics import edit_distance, evaluate as evaluate_strings
from crnn.model import count_parameters
from crnn.predict import DEFAULT_CHECKPOINT, CRNNReader
from crnn.train import CRNN_RESULTS_DIR


def save_error_grid(table: pd.DataFrame, path: Path, cols: int = 4, cell_w: int = 256, cell_h: int = 84,
                    max_items: int = 60):
    """Siatka błędnych odczytów: obraz tablicy, pod nim "etykieta > predykcja"."""
    errors = table[~table["correct"]].head(max_items)
    if errors.empty:
        return
    rows = (len(errors) + cols - 1) // cols
    grid = np.full((rows * cell_h, cols * cell_w), 255, np.uint8)
    for k, (_, r) in enumerate(errors.iterrows()):
        y, x = divmod(k, cols)
        image = load_image(r["filename"], grayscale=True)
        scale = min((cell_w - 4) / image.shape[1], (cell_h - 22) / image.shape[0])
        image = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))))
        y0, x0 = y * cell_h + 2, x * cell_w + 2
        grid[y0:y0 + image.shape[0], x0:x0 + image.shape[1]] = image
        cv2.putText(grid, f"{r['label']} > {r['pred'] or '-'}", (x0, y * cell_h + cell_h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, 0, 1)
    cv2.imwrite(str(path), grid)


def compare_with_cnn(summary: dict, split: str):
    cnn_path = RESULTS_DIR / "cnn" / "final" / f"summary_{split}.json"
    if not cnn_path.exists():
        print(f"\n(brak {cnn_path} - pomijam porównanie z CNN + segmentacją)")
        return
    cnn = json.loads(cnn_path.read_text(encoding="utf-8"))
    rows = [
        {"model": "CNN + segmentacja (heuristic)", **{k: cnn["heuristic"][k] for k in ("plate_accuracy", "cer", "length_accuracy")},
         "parameters": cnn["parameters"], "ms_per_plate_cpu": cnn.get("ms_per_plate_cpu")},
        {"model": "CNN + segmentacja (rerank)", **{k: cnn["rerank"][k] for k in ("plate_accuracy", "cer", "length_accuracy")},
         "parameters": cnn["parameters"], "ms_per_plate_cpu": cnn.get("ms_per_plate_cpu")},
        {"model": "CRNN (greedy CTC)", **{k: summary["metrics"][k] for k in ("plate_accuracy", "cer", "length_accuracy")},
         "parameters": summary["parameters"], "ms_per_plate_cpu": summary["ms_per_plate_cpu"]},
    ]
    print(f"\n=== Porównanie na podziale {split} ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    parser = argparse.ArgumentParser(description="Ewaluacja CRNN")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    reader = CRNNReader(args.checkpoint, device="cpu")
    out_dir = CRNN_RESULTS_DIR / args.checkpoint.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_split(args.split)
    labels = samples["label"].tolist()
    images = [load_image(f) for f in samples["filename"]]

    start = time.perf_counter()
    preds, confidences = reader.read_batch(images, batch_size=1)    # batch 1 = realny czas na tablicę
    ms_per_plate = (time.perf_counter() - start) * 1000 / len(images)

    metrics = evaluate_strings(preds, labels)
    metrics["top_confusions"] = [[f"{a}->{b}", n] for (a, b), n in metrics["top_confusions"]]

    table = samples[["filename", "label"]].copy()
    table["pred"] = preds
    table["confidence"] = np.round(confidences, 4)
    table["edit_distance"] = [edit_distance(p, t) for p, t in zip(preds, labels)]
    table["correct"] = table["pred"] == table["label"]
    table.to_csv(out_dir / f"predictions_{args.split}.csv", index=False)
    save_error_grid(table, out_dir / f"errors_{args.split}.png")

    summary = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "parameters": count_parameters(reader.model),
        "ms_per_plate_cpu": round(ms_per_plate, 1),
        "best_epoch": reader.info["metrics"].get("epoch"),
        "metrics": metrics,
        # Czy pewność modelu oddziela dobre odczyty od złych (przydatne do odrzucania odczytów)
        "mean_confidence_correct": float(table.loc[table["correct"], "confidence"].mean()),
        "mean_confidence_wrong": float(table.loc[~table["correct"], "confidence"].mean())
        if (~table["correct"]).any() else None,
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                        encoding="utf-8")

    print(f"=== CRNN na {args.split} ({len(labels)} tablic) ===")
    print(f"dokładność tablic {metrics['plate_accuracy']:.2%}  CER {metrics['cer']:.3f}  "
          f"dokładność długości {metrics['length_accuracy']:.2%}")
    print(f"pomyłki: {metrics['top_confusions']}")
    print(f"czas: {ms_per_plate:.1f} ms na tablicę (CPU)")
    compare_with_cnn(summary, args.split)
    print(f"\nWyniki: {out_dir}")


if __name__ == "__main__":
    main()
