"""Ablacje CRNN (etap 4): co daje każdy element konfiguracji.

Każdy wariant to konfiguracja domyślna z train.py (32x128, tu pod nazwą "base") z JEDNĄ zmianą. Dla każdego:
1. trening (train.py),
2. odczyt wszystkich tablic val (greedy CTC) - metryki z common/metrics.py,
3. odczyt tablic train BEZ augmentacji - luka train/val pokazuje przeuczenie.

"base" trenowany także z innymi ziarnami losowania - rozrzut pokazuje, jakie różnice są
w granicach szumu (przy 106 tablicach val jedna tablica to ~0,9 p.p.).

Wynik: experiments/results/crnn/ablations.csv (+ wypisana tabela).
Checkpointy wariantów: experiments/checkpoints/crnn/<nazwa>.pt. Model końcowy (h48w192_e250.pt)
jest tylko oceniany - nigdy trenowany ponownie ani nadpisywany.

    python experiments/crnn/ablations.py                         # wszystko (~3 h na CPU)
    python experiments/crnn/ablations.py --only base no_aug
    python experiments/crnn/ablations.py --skip-existing         # nie trenuj ponownie
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from common.data import load_image, load_split
from common.metrics import evaluate as evaluate_strings
from crnn.model import load_checkpoint
from crnn.predict import CRNNReader
from crnn.train import CHECKPOINT_DIR, CRNN_RESULTS_DIR, TrainConfig, train


BASE = TrainConfig(name="base")

ABLATIONS = {
    "base":       ("konfiguracja domyślna (32x128, width 32, 1x BiLSTM 128)", BASE),
    "base_seed1": ("inne ziarno losowania (1)", replace(BASE, name="base_seed1", seed=1)),
    "base_seed2": ("inne ziarno losowania (2)", replace(BASE, name="base_seed2", seed=2)),
    "no_aug":     ("bez augmentacji", replace(BASE, name="no_aug", augment=False)),
    "no_lstm":    ("bez BiLSTM (klasyfikator na kolumnach CNN)", replace(BASE, name="no_lstm", lstm_layers=0)),
    "lstm2":      ("2 warstwy BiLSTM", replace(BASE, name="lstm2", lstm_layers=2)),
    "pad":        ("margines 4% z lewej i prawej", replace(BASE, name="pad", pad=0.04)),
    # Rozmiar wejścia - dłuższy limit epok (250), bo większe wejście później wychodzi z płaskowyżu CTC
    "base_e250":    ("konfiguracja domyślna, 250 epok", replace(BASE, name="base_e250", epochs=250)),
    "w160_e250":    ("wejście 32x160 + margines, 250 epok",
                     replace(BASE, name="w160_e250", img_width=160, pad=0.04, epochs=250)),
    "w192_e250":    ("wejście 32x192 + margines, 250 epok",
                     replace(BASE, name="w192_e250", img_width=192, pad=0.04, epochs=250)),
    "h48w192_e250": ("wejście 48x192 + margines, 250 epok (MODEL KOŃCOWY)",
                     replace(BASE, name="h48w192_e250", img_height=48, img_width=192, pad=0.04, epochs=250)),
}

# Model końcowy - tylko ewaluacja, nigdy ponowny trening (wyniki testowe i porównanie końcowe go dotyczą)
FINAL_MODEL = "h48w192_e250"


def read_split(reader: CRNNReader, split: str) -> dict:
    samples = load_split(split)
    preds, _ = reader.read_batch([load_image(f) for f in samples["filename"]])
    return evaluate_strings(preds, samples["label"].tolist())


def run(name: str, config: TrainConfig, skip_existing: bool) -> dict:
    checkpoint = CHECKPOINT_DIR / f"{name}.pt"
    if name == FINAL_MODEL and not checkpoint.exists():
        print(f"[{name}] brak checkpointu modelu końcowego - pomijam (odtworzenie: patrz README)")
        return None
    if (skip_existing or name == FINAL_MODEL) and checkpoint.exists():
        best = load_checkpoint(checkpoint)[1]["metrics"]
        print(f"[{name}] checkpoint istnieje - pomijam trening")
    else:
        best = train(config, verbose=False)

    reader = CRNNReader(checkpoint, device="cpu")
    val = read_split(reader, "val")
    tr = read_split(reader, "train")
    row = {"name": name, "val_plate_acc": val["plate_accuracy"], "val_cer": val["cer"],
           "val_length_acc": val["length_accuracy"], "train_plate_acc_clean": tr["plate_accuracy"],
           "best_epoch": best["epoch"], "parameters": sum(p.numel() for p in reader.model.parameters()),
           "train_time_s": best.get("train_time_s")}
    print(f"[{name}] val tablice {row['val_plate_acc']:.2%} CER {row['val_cer']:.3f} | "
          f"train (bez aug.) {row['train_plate_acc_clean']:.2%} | epoka {row['best_epoch']}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Ablacje CRNN")
    parser.add_argument("--only", nargs="+", choices=list(ABLATIONS))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    path = CRNN_RESULTS_DIR / "ablations.csv"
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame()

    rows = []
    for name in args.only or ABLATIONS:
        description, config = ABLATIONS[name]
        row = run(name, config, args.skip_existing)
        if row is not None:
            rows.append({**row, "description": description})

    # Dopisanie do wcześniejszych wyników (--only nie kasuje pozostałych wierszy)
    table = pd.concat([previous[~previous["name"].isin([r["name"] for r in rows])] if len(previous) else previous,
                       pd.DataFrame(rows)])
    order = {n: i for i, n in enumerate(ABLATIONS)}
    table = table.sort_values("name", key=lambda s: s.map(order)).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)

    print("\n" + table.drop(columns=["description"]).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWyniki: {path}")


if __name__ == "__main__":
    main()
