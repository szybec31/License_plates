"""Ostateczne porównanie modeli na zbiorze testowym (każdy model osobno, te same obrazy i metryki).

Porównywane są modele KOŃCOWE - każdy wybrany wcześniej wyłącznie na val:
- CNN + segmentacja (etap 3): checkpoint cnn/final.pt, tryb "rerank" z wagami dobranymi na val,
- CRNN (etap 4): domyślny checkpoint z crnn/predict.py (h48w192_e250 - wybrany na val),
- fast-plate-ocr (gotowy model bez uczenia): cct-xs-v2-global-model (najlepszy z 4 modeli na val).

Dla każdego modelu:
- metryki z etapu 0 (common/metrics.py): dokładność tablic, CER, dokładność długości,
- 95% przedział ufności dokładności tablic (Wilson) - przy ~110 tablicach jest szeroki (+-7-8 p.p.),
- dokładność osobno dla tablic jedno- i dwurzędowych (proporcje obrazu h/w > TWO_ROW_RATIO),
- czas odczytu jednej tablicy na CPU (obrazy podawane pojedynczo, po rozgrzewce),
- liczba parametrów.
Dodatkowo dokładny test McNemara dla każdej pary modeli (na tych samych tablicach): czy różnica
dokładności jest istotna statystycznie.

OGRANICZENIE fast-plate-ocr: zbiór danych jest publiczny, model mógł widzieć te obrazy podczas
uczenia - jego wynik to optymistyczne oszacowanie z góry (patrz README).

Wyniki: experiments/results/final_comparison/
    comparison_<split>.csv   - tabela metryk,
    mcnemar_<split>.csv      - testy istotności dla par modeli,
    predictions_<split>.csv  - odczyt każdej tablicy przez każdy model (kolumny obok siebie),
    summary_<split>.json     - wszystko powyżej + najczęstsze pomyłki znaków.

    python experiments/final_comparison.py                # test
    python experiments/final_comparison.py --split val    # kontrolnie na val
"""
import argparse
import json
import sys
import time
from math import comb, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import ALPHABET, RESULTS_DIR, ROOT_DIR, load_image, load_split
from common.metrics import evaluate as evaluate_strings


OUT_DIR = RESULTS_DIR / "final_comparison"
CNN_CHECKPOINT = ROOT_DIR / "experiments" / "checkpoints" / "cnn" / "final.pt"
FAST_PLATE_OCR_MODEL = "cct-xs-v2-global-model"
TWO_ROW_RATIO = 0.45          # h/w powyżej - tablica dwurzędowa (kwadratowa)


# ---------- modele: każdy jako funkcja obraz BGR -> tekst, plus liczba parametrów ----------

def load_cnn():
    from cnn_segmentation.predict import PlateReader
    reader = PlateReader(CNN_CHECKPOINT, device="cpu", mode="rerank")
    params = sum(p.numel() for p in reader.model.parameters())
    return "CNN + segmentacja (rerank)", lambda image: reader.read(image).text, params


def load_crnn():
    from crnn.predict import DEFAULT_CHECKPOINT, CRNNReader
    reader = CRNNReader(DEFAULT_CHECKPOINT, device="cpu")
    params = sum(p.numel() for p in reader.model.parameters())
    return f"CRNN ({DEFAULT_CHECKPOINT.stem})", lambda image: reader.read(image)[0], params


def load_fast_plate_ocr():
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer

    options = ort.SessionOptions()
    options.log_severity_level = 3
    recognizer = LicensePlateRecognizer(FAST_PLATE_OCR_MODEL, device="cpu", sess_options=options)
    rgb = recognizer.config.image_color_mode == "rgb"

    def read(image):
        # Biblioteka zakłada, że tablica numpy ma już tryb kolorów modelu (RGB albo skala szarości)
        array = cv2.cvtColor(image, cv2.COLOR_BGR2RGB if rgb else cv2.COLOR_BGR2GRAY)
        text = recognizer.run_one(array).plate
        return "".join(c for c in text.upper() if c in ALPHABET)

    return f"fast-plate-ocr ({FAST_PLATE_OCR_MODEL})*", read, None


LOADERS = [load_cnn, load_crnn, load_fast_plate_ocr]


# ---------- statystyka ----------

def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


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
    parser = argparse.ArgumentParser(description="Ostateczne porównanie modeli (każdy osobno)")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    samples = load_split(args.split)
    labels = samples["label"].tolist()
    images = [load_image(f) for f in samples["filename"]]
    two_row = np.array([im.shape[0] / im.shape[1] > TWO_ROW_RATIO for im in images])

    table = samples[["filename", "label"]].copy()
    table["plate_type"] = np.where(two_row, "dwurzędowa", "jednorzędowa")
    rows, correct, details = [], {}, {}

    for loader in LOADERS:
        name, read, params = loader()
        preds, ms = run_model(read, images, name)
        m = evaluate_strings(preds, labels)
        ok = np.array([p == t for p, t in zip(preds, labels)])
        low, high = wilson_interval(int(ok.sum()), len(ok))

        table[f"pred: {name}"] = preds
        correct[name] = ok
        details[name] = {"top_confusions": [[f"{a}->{b}", n] for (a, b), n in m["top_confusions"]]}
        rows.append({
            "model": name,
            "plate_accuracy": m["plate_accuracy"],
            "ci95_low": low, "ci95_high": high,
            "cer": m["cer"],
            "length_accuracy": m["length_accuracy"],
            "acc_one_row": ok[~two_row].mean(),
            "acc_two_row": ok[two_row].mean() if two_row.any() else np.nan,
            "ms_per_plate_cpu": round(ms, 1),
            "parameters": params,
        })

    comparison = pd.DataFrame(rows)
    names = list(correct)
    tests = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            only_a, only_b, p = mcnemar_exact(correct[names[i]], correct[names[j]])
            tests.append({"model_A": names[i], "model_B": names[j], "only_A_correct": only_a,
                          "only_B_correct": only_b, "p_value": p, "significant_0.05": p < 0.05})
    mcnemar = pd.DataFrame(tests)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUT_DIR / f"comparison_{args.split}.csv", index=False)
    mcnemar.to_csv(OUT_DIR / f"mcnemar_{args.split}.csv", index=False)
    table.to_csv(OUT_DIR / f"predictions_{args.split}.csv", index=False)
    summary = {"split": args.split, "n": len(labels), "two_row_plates": int(two_row.sum()),
               "models": comparison.replace({np.nan: None}).to_dict("records"),
               "mcnemar": mcnemar.to_dict("records"), "details": details,
               "note": "* fast-plate-ocr: publiczny zbiór danych - model mógł widzieć te obrazy podczas uczenia"}
    (OUT_DIR / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                        encoding="utf-8")

    pct = lambda v: f"{v:.1%}"
    shown = comparison.assign(
        plate_accuracy=[f"{pct(r.plate_accuracy)} [{pct(r.ci95_low)}-{pct(r.ci95_high)}]" for r in comparison.itertuples()],
        cer=comparison["cer"].map("{:.3f}".format),
        length_accuracy=comparison["length_accuracy"].map(pct),
        acc_one_row=comparison["acc_one_row"].map(pct),
        acc_two_row=comparison["acc_two_row"].map(lambda v: "-" if pd.isna(v) else pct(v)),
        parameters=comparison["parameters"].map(lambda v: "-" if pd.isna(v) else f"{int(v):,}"),
    ).drop(columns=["ci95_low", "ci95_high"])

    print(f"\n=== Ostateczne porównanie na {args.split} ({len(labels)} tablic, "
          f"w tym {int(two_row.sum())} dwurzędowych) ===")
    print(shown.to_string(index=False))
    print("\nDokładność tablic: wartość [95% przedział ufności Wilsona]")
    print("\n=== Test McNemara (te same tablice) ===")
    print(mcnemar.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n* fast-plate-ocr: zbiór danych jest publiczny - model mógł widzieć te obrazy podczas uczenia,")
    print("  wynik to optymistyczne oszacowanie z góry (patrz README).")
    print(f"\nWyniki: {OUT_DIR}")


if __name__ == "__main__":
    main()
