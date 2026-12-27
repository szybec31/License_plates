"""Ostateczne porównanie modeli na zbiorze testowym (każdy model osobno, te same obrazy i metryki).

Uruchamiać RAZ dla każdego zbioru, po wyborze wariantów na val (ablations.py):
- CNN + segmentacja: wariant --cnn-variant (domyślnie base), tryb rerank z wagami zapisanymi w checkpoincie,
- CRNN: wariant --crnn-variant (domyślnie h48w192),
- fast-plate-ocr (gotowy model bez uczenia): --ocr-model, jeden przebieg (brak losowości).

CNN i CRNN oceniane są dla każdego ziarna osobno, wynikiem jest średnia ± odchylenie standardowe po
ziarnach. To uśrednianie METRYK, a nie łączenie odczytów kilku sieci. Raportowane są też:
- 95% przedział ufności średniej dokładności (bootstrap po tablicach) - niepewność wynikająca
  z małego zbioru testowego, której odchylenie po ziarnach nie pokazuje,
- różnice między modelami z przedziałem bootstrap na tych samych tablicach (istotne, gdy bez zera),
- dokładny test McNemara dla każdego ziarna.

OGRANICZENIE fast-plate-ocr: zbiór danych jest publiczny, model mógł widzieć te obrazy podczas
uczenia - jego wynik to optymistyczne oszacowanie z góry (patrz README).

Wyniki: experiments/results/<zbiór>/final_comparison/
    comparison_<split>.csv  - średnia i odchylenie każdej metryki,
    runs_<split>.csv        - metryki każdego ziarna,
    differences_<split>.csv - różnice między modelami, mcnemar_<split>.csv - testy dla ziaren,
    predictions_<split>.csv - każdy odczyt (model, ziarno, tablica).

    python experiments/final_comparison.py --dataset dataset
    python experiments/final_comparison.py --dataset dataset_old
"""
import argparse
import sys
import time
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import ALPHABET, CHECKPOINTS_DIR, DATASET_NAME, RESULTS_DIR, load_image, load_split
from common.experiments import DEFAULT_SEEDS, mean_std, require_finished, run_name
from common.metrics import evaluate as evaluate_strings


OUT_DIR = RESULTS_DIR / "final_comparison"
TWO_ROW_RATIO = 0.45          # h/w powyżej - tablica dwurzędowa (kwadratowa)
BOOTSTRAP_SAMPLES = 10_000
METRICS = ["plate_accuracy", "plate_accuracy_o0i1", "cer", "length_accuracy", "acc_one_row", "acc_two_row"]


# ---------- modele: każdy jako funkcja obraz BGR -> tekst, plus liczba parametrów ----------

def checkpoint_of(model: str, variant: str, seed: int) -> Path:
    name = run_name(variant, seed)
    require_finished(model, name)
    return CHECKPOINTS_DIR / model / f"{name}.pt"


def load_cnn(variant: str, seed: int):
    from cnn_segmentation.predict import PlateReader
    reader = PlateReader(checkpoint_of("cnn", variant, seed), device="cpu", mode="rerank")
    return lambda image: reader.read(image).text, sum(p.numel() for p in reader.model.parameters())


def load_crnn(variant: str, seed: int):
    from crnn.predict import CRNNReader
    reader = CRNNReader(checkpoint_of("crnn", variant, seed), device="cpu")
    return lambda image: reader.read(image)[0], sum(p.numel() for p in reader.model.parameters())


def load_fast_plate_ocr(model_name: str, seed=None):
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer

    options = ort.SessionOptions()
    options.log_severity_level = 3
    recognizer = LicensePlateRecognizer(model_name, device="cpu", sess_options=options)
    rgb = recognizer.config.image_color_mode == "rgb"

    def read(image):
        # Biblioteka zakłada, że tablica numpy ma już tryb kolorów modelu (RGB albo skala szarości)
        array = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if rgb else cv2.COLOR_BGR2GRAY)
        text = recognizer.run_one(array).plate
        return "".join(c for c in text.upper() if c in ALPHABET)

    return read, None


# ---------- statystyka ----------

def bootstrap_interval(per_plate: np.ndarray) -> tuple[float, float]:
    """95% przedział średniej po tablicach (losowanie tablic ze zwracaniem)."""
    rng = np.random.default_rng(0)
    index = rng.integers(0, len(per_plate), size=(BOOTSTRAP_SAMPLES, len(per_plate)))
    low, high = np.percentile(per_plate[index].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Dokładny (dwumianowy) test McNemara dla poprawności dwóch modeli na tych samych tablicach.

    Zwraca: (tylko A poprawny, tylko B poprawny, p-value). Liczą się tylko tablice, na których
    modele się różnią - tablice dobre / złe dla obu nie mówią nic o różnicy.
    """
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p


# ---------- porównanie ----------

def run_model(read, images: list[np.ndarray], name: str) -> tuple[list[str], float]:
    read(images[0])                                    # rozgrzewka (pierwsze wywołanie jest wolniejsze)
    preds, start = [], time.perf_counter()
    for image in tqdm(images, desc=name, leave=False):
        preds.append(read(image))
    return preds, (time.perf_counter() - start) * 1000 / len(images)


def main():
    parser = argparse.ArgumentParser(description="Ostateczne porównanie modeli (każdy osobno)",
                                     epilog="zbiór danych: --dataset dataset | dataset_old")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--cnn-variant", default="base")
    parser.add_argument("--crnn-variant", default="h48w192")
    parser.add_argument("--ocr-model", default="cct-xs-v2-global-model")
    args = parser.parse_args()

    models = [
        ("cnn", args.cnn_variant, load_cnn, args.seeds),
        ("crnn", args.crnn_variant, load_crnn, args.seeds),
        ("fast-plate-ocr", args.ocr_model, load_fast_plate_ocr, [None]),
    ]
    # Najpierw sprawdzenie, czy wszystkie przebiegi są gotowe - zanim cokolwiek policzymy na teście
    for model, variant, _, seeds in models[:2]:
        for seed in seeds:
            checkpoint_of(model, variant, seed)

    samples = load_split(args.split)
    labels = samples["label"].tolist()
    images = [load_image(f) for f in samples["filename"]]
    two_row = np.array([im.shape[0] / im.shape[1] > TWO_ROW_RATIO for im in images])

    runs, predictions, correct = [], [], {}
    for model, variant, loader, seeds in models:
        matrix = []
        for seed in seeds:
            read, params = loader(variant, seed)
            preds, ms = run_model(read, images, f"{model} {variant} {'' if seed is None else seed}")
            m = evaluate_strings(preds, labels)
            ok = np.array([p == t for p, t in zip(preds, labels)])
            matrix.append(ok)
            runs.append({"model": model, "variant": variant, "seed": "-" if seed is None else seed,
                         **{k: m[k] for k in ("plate_accuracy", "plate_accuracy_o0i1", "cer", "length_accuracy")},
                         "acc_one_row": ok[~two_row].mean() if (~two_row).any() else np.nan,
                         "acc_two_row": ok[two_row].mean() if two_row.any() else np.nan,
                         "ms_per_plate_cpu": ms, "parameters": params})
            predictions.append(samples[["filename", "label"]].assign(
                model=model, variant=variant, seed="-" if seed is None else seed, pred=preds,
                plate_type=np.where(two_row, "dwurzędowa", "jednorzędowa")))
        correct[model] = np.array(matrix)              # ziarna x tablice
    runs = pd.DataFrame(runs)

    rows = []
    for model, variant, _, _ in models:
        part = runs[runs["model"] == model]
        low, high = bootstrap_interval(correct[model].mean(axis=0))
        row = {"model": model, "variant": variant, "seeds": len(part)}
        for metric in METRICS:
            row[f"{metric}_mean"], row[f"{metric}_std"] = part[metric].mean(), part[metric].std(ddof=1)
        row.update({"ci95_low": low, "ci95_high": high, "ms_per_plate_cpu": part["ms_per_plate_cpu"].mean(),
                    "parameters": part["parameters"].iloc[0]})
        rows.append(row)
    comparison = pd.DataFrame(rows)

    differences, tests = [], []
    names = list(correct)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            per_plate = correct[b].mean(axis=0) - correct[a].mean(axis=0)
            low, high = bootstrap_interval(per_plate)
            differences.append({"model_A": a, "model_B": b, "B_minus_A": per_plate.mean(),
                                "ci95_low": low, "ci95_high": high, "significant": low > 0 or high < 0})
            for k in range(max(len(correct[a]), len(correct[b]))):
                # Model bez ziaren (jeden wiersz) porównywany jest z każdym ziarnem drugiego modelu
                ok_a, ok_b = correct[a][min(k, len(correct[a]) - 1)], correct[b][min(k, len(correct[b]) - 1)]
                only_a, only_b, p = mcnemar_exact(ok_a, ok_b)
                tests.append({"model_A": a, "model_B": b, "seed": args.seeds[k], "only_A_correct": only_a,
                              "only_B_correct": only_b, "p_value": p})
    differences, tests = pd.DataFrame(differences), pd.DataFrame(tests)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in [("comparison", comparison), ("runs", runs), ("differences", differences),
                        ("mcnemar", tests), ("predictions", pd.concat(predictions))]:
        table.to_csv(OUT_DIR / f"{name}_{args.split}.csv", index=False)

    shown = comparison[["model", "variant", "seeds"]].copy()
    for metric in METRICS:
        shown[metric] = [mean_std(m, s, metric != "cer")
                         for m, s in zip(comparison[f"{metric}_mean"], comparison[f"{metric}_std"])]
    shown["CI95 tablic"] = [f"{lo:.1%}-{hi:.1%}" for lo, hi in zip(comparison["ci95_low"], comparison["ci95_high"])]
    shown["ms"] = comparison["ms_per_plate_cpu"].round(1)

    print(f"\n=== {DATASET_NAME}: porównanie na {args.split} ({len(labels)} tablic, "
          f"w tym {int(two_row.sum())} dwurzędowych), średnia ± odchylenie po ziarnach ===")
    print(shown.to_string(index=False))
    print("\n=== Różnice dokładności tablic (B - A) z 95% przedziałem bootstrap ===")
    print(differences.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Test McNemara dla poszczególnych ziaren ===")
    print(tests.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nfast-plate-ocr: publiczny zbiór danych - model mógł widzieć te obrazy podczas uczenia,")
    print("wynik to optymistyczne oszacowanie z góry (patrz README).")
    print(f"\nWyniki: {OUT_DIR}")


if __name__ == "__main__":
    main()
