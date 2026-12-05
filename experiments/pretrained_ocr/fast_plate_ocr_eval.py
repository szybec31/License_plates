"""Model odniesienia: gotowy OCR tablic rejestracyjnych fast-plate-ocr, bez uczenia na naszych danych.

fast-plate-ocr (https://github.com/ankandrew/fast-plate-ocr) udostępnia modele wytrenowane przez
autora na dużych zbiorach wyciętych tablic z wielu krajów. Model dostaje cały obraz tablicy i od razu
zwraca jej tekst (stała liczba pozycji + znak wypełnienia, bez segmentacji i bez CTC), a modele
"global" dodatkowo kraj. Używamy go "tak jak jest" - wejście przygotowuje sama biblioteka według
konfiguracji modelu, a wynik tylko ograniczamy do alfabetu naszych etykiet.

Porównywane modele z repozytorium biblioteki (MODELS); model wybieramy na val, a test uruchamiamy
tylko dla wybranego (tak jak dla pozostałych modeli).

OGRANICZENIE: zbiór danych tego projektu (European License Plates z Kaggle) jest publiczny, a autor
biblioteki nie publikuje dokładnej listy obrazów użytych do uczenia. Nie można wykluczyć, że część
naszych obrazów val / test (lub inne zdjęcia tych samych tablic) była w zbiorze uczącym tych modeli.
Wynik należy więc traktować jako optymistyczne oszacowanie z góry, a nie jako wynik na danych,
których model nie widział - w przeciwieństwie do naszych modeli, uczonych wyłącznie na train.

Wyniki: experiments/results/pretrained_ocr/fast_plate_ocr_<model>/
    predictions_<split>.csv, summary_<split>.json, errors_<split>.png

Instalacja (jednorazowo; wagi ~5 MB na model pobierane do ~/.cache/fast-plate-ocr przy 1. użyciu):
    python -m pip install "fast-plate-ocr[onnx]"

Przykłady:
    python experiments/pretrained_ocr/fast_plate_ocr_eval.py --split val                  # wszystkie modele
    python experiments/pretrained_ocr/fast_plate_ocr_eval.py --split test --model cct-xs-v2-global-model
                                                                     # model wybrany na val
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from common.data import ALPHABET, DATASET_DIR, RESULTS_DIR, load_split
from common.metrics import edit_distance, evaluate as evaluate_strings
from crnn.evaluate import save_error_grid


OUT_DIR = RESULTS_DIR / "pretrained_ocr"
MODELS = [
    "cct-s-v2-global-model",                 # zalecany przez autora domyślny model (globalny)
    "cct-xs-v2-global-model",                # mniejszy wariant
    "global-plates-mobile-vit-v2-model",     # globalny, backbone MobileViT-2
    "european-plates-mobile-vit-v2-model",   # tylko tablice europejskie
]


def normalize(text: str) -> str:
    return "".join(c for c in text.upper() if c in ALPHABET)


def confidence(prediction) -> float:
    """Średnia pewność znaków odczytanych (bez pozycji wypełnienia)."""
    n = len(prediction.plate)
    probs = np.asarray(prediction.char_probs, dtype=float)[:n] if prediction.char_probs is not None else []
    return float(np.mean(probs)) if len(probs) else 0.0


def evaluate_model(model_name: str, samples: pd.DataFrame, split: str) -> dict:
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer

    options = ort.SessionOptions()
    options.log_severity_level = 3       # bez ostrzeżeń onnxruntime o kształtach (modele MobileViT), nie wpływają na wynik
    recognizer = LicensePlateRecognizer(model_name, device="cpu", sess_options=options)
    paths = [str(DATASET_DIR / f) for f in samples["filename"]]
    labels = samples["label"].tolist()

    recognizer.run(paths[0])                         # rozgrzewka (pierwsze wywołanie ONNX jest wolniejsze)
    start = time.perf_counter()
    outputs = [recognizer.run_one(p, return_confidence=True) for p in paths]   # pojedynczo = realny czas
    ms_per_plate = (time.perf_counter() - start) * 1000 / len(paths)

    preds = [normalize(o.plate) for o in outputs]
    metrics = evaluate_strings(preds, labels)
    metrics["top_confusions"] = [[f"{a}->{b}", n] for (a, b), n in metrics["top_confusions"]]

    out_dir = OUT_DIR / f"fast_plate_ocr_{model_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = samples[["filename", "label"]].copy()
    table["pred"] = preds
    table["confidence"] = np.round([confidence(o) for o in outputs], 4)
    table["region"] = [o.region for o in outputs]
    table["edit_distance"] = [edit_distance(p, t) for p, t in zip(preds, labels)]
    table["correct"] = table["pred"] == table["label"]
    table.to_csv(out_dir / f"predictions_{split}.csv", index=False)
    save_error_grid(table, out_dir / f"errors_{split}.png")

    summary = {"model": f"fast-plate-ocr {model_name} (gotowy, bez uczenia)", "split": split,
               "ms_per_plate_cpu": round(ms_per_plate, 1), "metrics": metrics,
               "limitation": "publiczny zbiór danych - możliwe, że obrazy były w zbiorze uczącym modelu"}
    (out_dir / f"summary_{split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    print(f"[{model_name}] dokładność tablic {metrics['plate_accuracy']:.2%}  CER {metrics['cer']:.3f}  "
          f"dokładność długości {metrics['length_accuracy']:.2%}  ({ms_per_plate:.1f} ms/tablicę)")
    print(f"    pomyłki: {metrics['top_confusions'][:6]}")
    return {"model": model_name, **{k: metrics[k] for k in ("plate_accuracy", "cer", "length_accuracy")},
            "ms_per_plate_cpu": round(ms_per_plate, 1)}


def main():
    parser = argparse.ArgumentParser(description="Model odniesienia: fast-plate-ocr bez uczenia")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--model", default="all", choices=MODELS + ["all"])
    args = parser.parse_args()

    try:
        import fast_plate_ocr  # noqa: F401
    except ImportError:
        sys.exit('Brak biblioteki fast-plate-ocr - zainstaluj: python -m pip install "fast-plate-ocr[onnx]"')

    samples = load_split(args.split)
    models = MODELS if args.model == "all" else [args.model]
    rows = [evaluate_model(m, samples, args.split) for m in models]

    print(f"\n=== fast-plate-ocr na {args.split} ({len(samples)} tablic) ===")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nUwaga: zbiór danych jest publiczny - modele mogły go widzieć podczas uczenia (patrz README).")
    print(f"Wyniki: {OUT_DIR}")


if __name__ == "__main__":
    main()
