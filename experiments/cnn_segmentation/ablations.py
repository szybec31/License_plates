"""Ablacje CNN z segmentacją (etap 3): co daje każdy element konfiguracji.

Każdy wariant to konfiguracja "final" z JEDNĄ zmianą. Dla każdego:
1. trening (train.py) na tych samych danych,
2. dokładność na wycinkach walidacyjnych (chars_aligned/val),
3. cały pipeline na wszystkich tablicach val - tryb heuristic i rerank (wagi z predict.py).

Dodatkowo "final" trenowany z innymi ziarnami losowania - pokazuje, jak duży jest
rozrzut wyników przy samym innym losowaniu (różnice mniejsze od niego nie są istotne).

Wynik: experiments/results/cnn/ablations.csv (+ wypisana tabela markdown).
Istniejący checkpoint final.pt jest tylko oceniany - nigdy trenowany ponownie ani nadpisywany.

    python experiments/cnn_segmentation/ablations.py                 # wszystko (~1 h na CPU)
    python experiments/cnn_segmentation/ablations.py --only no_aug no_noise
    python experiments/cnn_segmentation/ablations.py --skip-existing # nie trenuj ponownie
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch

from cnn_segmentation.evaluate import evaluate_pipeline, oracle_accuracy, read_all_variants
from cnn_segmentation.model import load_checkpoint
from cnn_segmentation.predict import DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA, PlateReader
from cnn_segmentation.train import CHECKPOINT_DIR, CNN_RESULTS_DIR, TrainConfig, train


FINAL = TrainConfig(name="final", data="chars_aligned")

ABLATIONS = {
    "final":           ("konfiguracja końcowa", FINAL),
    "final_seed1":     ("inne ziarno losowania (1)", replace(FINAL, name="final_seed1", seed=1)),
    "final_seed2":     ("inne ziarno losowania (2)", replace(FINAL, name="final_seed2", seed=2)),
    "weak_labels":     ("dane z etapu 2 (bez uzgadniania etykiet)", replace(FINAL, name="weak_labels", data="chars")),
    "no_aug":          ("bez augmentacji", replace(FINAL, name="no_aug", augment=False)),
    "no_noise":        ("bez klasy noise (36 klas)", replace(FINAL, name="no_noise", with_noise=False)),
    "balance_none":    ("bez ważenia klas", replace(FINAL, name="balance_none", balancing="none")),
    "balance_sampler": ("WeightedRandomSampler zamiast wag", replace(FINAL, name="balance_sampler", balancing="sampler")),
    "blocks2":         ("2 bloki konwolucyjne zamiast 3", replace(FINAL, name="blocks2", blocks=2)),
    "width16":         ("węższa sieć (16-32-64 kanały)", replace(FINAL, name="width16", width=16)),
}


def markdown_table(df: pd.DataFrame) -> str:
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def run(name: str, config: TrainConfig, skip_existing: bool) -> dict:
    checkpoint = CHECKPOINT_DIR / f"{name}.pt"
    # Istniejący model końcowy (final.pt) nigdy nie jest trenowany ponownie - dotyczą go
    # wagi rerank w predict.py, wyniki testowe i porównanie końcowe
    if (skip_existing or name == "final") and checkpoint.exists():
        best = load_checkpoint(checkpoint)[1]["metrics"]
        print(f"[{name}] checkpoint istnieje - pomijam trening")
    else:
        best = train(config, verbose=False)

    reader = PlateReader(checkpoint, device="cpu")
    samples, readings, _ = read_all_variants(reader, "val")
    labels = samples["label"].tolist()
    row = {"name": name, "val_char_acc": best["val_char_acc"], "best_epoch": best["epoch"],
           "parameters": sum(p.numel() for p in reader.model.parameters()),
           "train_time_s": best.get("train_time_s")}
    for mode in ["heuristic", "rerank"]:
        metrics, _ = evaluate_pipeline(samples, readings, labels, mode, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_GAMMA)
        row[f"{mode}_plate_acc"] = metrics["plate_accuracy"]
        row[f"{mode}_cer"] = metrics["cer"]
    row["oracle_plate_acc"] = oracle_accuracy(readings, labels)
    print(f"[{name}] znaki {row['val_char_acc']:.2%} | tablice heuristic {row['heuristic_plate_acc']:.2%} "
          f"rerank {row['rerank_plate_acc']:.2%} (CER {row['rerank_cer']:.3f})")
    return row


def main():
    parser = argparse.ArgumentParser(description="Ablacje CNN z segmentacją")
    parser.add_argument("--only", nargs="+", choices=list(ABLATIONS))
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))

    path = CNN_RESULTS_DIR / "ablations.csv"
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame()
    rows = []
    for name in args.only or ABLATIONS:
        description, config = ABLATIONS[name]
        row = run(name, config, args.skip_existing)
        row["description"] = description
        rows.append(row)

    table = pd.DataFrame(rows)
    if not previous.empty:   # dopisz / nadpisz wiersze, zachowując wcześniejsze wyniki
        table = pd.concat([previous[~previous["name"].isin(table["name"])], table])
    order = {n: i for i, n in enumerate(ABLATIONS)}
    table = table.sort_values("name", key=lambda s: s.map(order)).reset_index(drop=True)
    table.to_csv(path, index=False)

    show = table[["name", "description", "val_char_acc", "heuristic_plate_acc", "rerank_plate_acc",
                  "rerank_cer", "oracle_plate_acc", "parameters"]].copy()
    for col in ["val_char_acc", "heuristic_plate_acc", "rerank_plate_acc", "oracle_plate_acc"]:
        show[col] = (show[col] * 100).round(1)
    show["rerank_cer"] = show["rerank_cer"].round(3)
    print("\n" + markdown_table(show))
    print(f"\nZapisano: {path}")


if __name__ == "__main__":
    main()
