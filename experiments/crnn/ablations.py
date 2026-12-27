"""Ablacje i eksperymenty CRNN powtarzane na wielu ziarnach (średnia ± odchylenie standardowe).

Każdy wariant różni się JEDNĄ zmianą od wariantu odniesienia: "base", a dla w160 / w192 - "pad"
(32x128 z marginesem). Domyślnie uruchamiany jest zestaw podstawowy (base, no_aug, no_lstm, h48w192)
na 3 ziarnach; pozostałe warianty: --group all albo --only. Wszystkie warianty uczone są przez pełny harmonogram OneCycle (bez early
stoppingu, zapisywana jest najlepsza epoka na val). Dzięki temu warianty, które później wychodzą
z płaskowyżu CTC, mają taki sam budżet uczenia jak pozostałe.

Dla każdego przebiegu: odczyt wszystkich tablic val oraz tablic train bez augmentacji (luka = przeuczenie).
Zbiór testowy NIE jest tu używany - służy do niego final_comparison.py.

    python experiments/crnn/ablations.py --dataset dataset                     # zestaw podstawowy, 3 ziarna
    python experiments/crnn/ablations.py --dataset dataset --only base no_aug  # 3x base i 3x no_aug
    python experiments/crnn/ablations.py --dataset dataset --group all         # wszystkie warianty
    python experiments/crnn/ablations.py --dataset dataset_old --group ablation
    python experiments/crnn/ablations.py --dataset dataset --seeds 10 100      # wybrane ziarna
    python experiments/crnn/ablations.py --dataset dataset --smoke             # szybka próba działania
"""
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import load_image, load_split
from common.experiments import Variant, parse_args, run_all
from common.metrics import evaluate as evaluate_strings
from crnn.predict import CRNNReader
from crnn.train import CHECKPOINT_DIR, TrainConfig, train


EPOCHS = 250
BASE = TrainConfig(epochs=EPOCHS, patience=EPOCHS)     # patience = epochs: pełny harmonogram
PAD = replace(BASE, pad=0.04)

VARIANTS = {
    "base":       Variant("base", "konfiguracja odniesienia: 32x128, width 32, 1x BiLSTM 128, augmentacja", BASE),
    # ablacje - usunięty lub ograniczony element
    "no_aug":     Variant("ablation", "bez augmentacji", replace(BASE, augment=False), main=True),
    "aug_geo":    Variant("ablation", "tylko augmentacja geometryczna", replace(BASE, aug_kind="geometric")),
    "aug_photo":  Variant("ablation", "tylko augmentacja wyglądu (rozmycie, jasność, szum, grubość)",
                          replace(BASE, aug_kind="photometric")),
    "no_lstm":    Variant("ablation", "bez BiLSTM (klasyfikator na kolumnach CNN)", replace(BASE, lstm_layers=0),
                          main=True),
    "no_dropout": Variant("ablation", "bez dropoutu", replace(BASE, dropout=0.0)),
    "conv3":      Variant("ablation", "3 bloki konwolucyjne zamiast 4 (bez ostatniego)", replace(BASE, conv_blocks=3)),
    "conv2":      Variant("ablation", "2 bloki konwolucyjne zamiast 4", replace(BASE, conv_blocks=2)),
    # eksperymenty - inna wartość parametru
    "lstm2":      Variant("experiment", "2 warstwy BiLSTM", replace(BASE, lstm_layers=2)),
    "width16":    Variant("experiment", "węższa sieć (16-32-64 kanały)", replace(BASE, width=16)),
    "width64":    Variant("experiment", "szersza sieć (64-128-256 kanałów)", replace(BASE, width=64)),
    "lstm_h64":   Variant("experiment", "mniejszy BiLSTM (64 jednostki)", replace(BASE, lstm_hidden=64)),
    "lstm_h256":  Variant("experiment", "większy BiLSTM (256 jednostek)", replace(BASE, lstm_hidden=256)),
    "data50":     Variant("experiment", "połowa tablic treningowych (tyle samo kroków uczenia)",
                          replace(BASE, train_fraction=0.5, epochs=2 * EPOCHS, patience=2 * EPOCHS)),
    "pad":        Variant("experiment", "margines 4% z lewej i prawej", PAD),
    "w160":       Variant("experiment", "wejście 32x160 + margines", replace(PAD, img_width=160), "pad"),
    "w192":       Variant("experiment", "wejście 32x192 + margines", replace(PAD, img_width=192), "pad"),
    # w zestawie podstawowym porównywany bezpośrednio z base (rozmiar wejścia i margines jako jedna zmiana)
    "h48w192":    Variant("experiment", "wejście 48x192 + margines 4%", replace(PAD, img_height=48, img_width=192),
                          main=True),
}

METRICS = ["val_plate_acc", "val_plate_acc_o0i1", "val_cer", "val_length_acc", "train_plate_acc_clean"]


def read_split(reader: CRNNReader, split: str) -> dict:
    samples = load_split(split)
    preds, _ = reader.read_batch([load_image(f) for f in samples["filename"]])
    return evaluate_strings(preds, samples["label"].tolist())


def run_one(config: TrainConfig) -> dict:
    best = train(config, verbose=False)
    reader = CRNNReader(CHECKPOINT_DIR / f"{config.name}.pt", device="cpu")
    val, tr = read_split(reader, "val"), read_split(reader, "train")
    return {"val_plate_acc": val["plate_accuracy"], "val_plate_acc_o0i1": val["plate_accuracy_o0i1"],
            "val_cer": val["cer"], "val_length_acc": val["length_accuracy"],
            "train_plate_acc_clean": tr["plate_accuracy"], "best_epoch": best["epoch"],
            "parameters": best["parameters"], "train_time_s": best["train_time_s"]}


if __name__ == "__main__":
    run_all("crnn", VARIANTS, parse_args("Ablacje i eksperymenty CRNN", VARIANTS), CHECKPOINT_DIR,
            run_one, METRICS, main_metric="val_plate_acc")
