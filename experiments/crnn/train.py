"""Trening CRNN (CNN + BiLSTM + CTC) na całych tablicach (etap 4).

Dane: podział z make_split.py, etykieta = tekst tablicy z nazwy pliku (bez etykiet znaków).
Kryterium early stoppingu: dokładność odczytu całych tablic walidacyjnych (przy remisie niższy CER),
dekodowanie greedy CTC.

Wyniki:
- experiments/checkpoints/<zbiór>/crnn/<nazwa>.pt         - najlepszy model (poza gitem),
- experiments/results/<zbiór>/crnn/<nazwa>/history.csv    - przebieg treningu epoka po epoce,
- experiments/results/<zbiór>/crnn/<nazwa>/training_curves.png - wykresy loss / dokładności / CER.

To pojedynczy trening do prób. Eksperymenty na wielu ziarnach uruchamia ablations.py.

Przykłady:
    python experiments/crnn/train.py --dataset dataset       # konfiguracja domyślna 32x128 ("default")
    python experiments/crnn/train.py --name no_aug --no-augment
    python experiments/crnn/train.py --name small --width 32 --lstm-hidden 64
"""
import argparse
import random
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from common.data import CHECKPOINTS_DIR, RESULTS_DIR
from common.metrics import cer, plate_accuracy
from crnn.dataset import BLANK, NUM_CLASSES, PlateDataset, collate
from crnn.model import build_model, count_parameters, greedy_decode, save_checkpoint


CHECKPOINT_DIR = CHECKPOINTS_DIR / "crnn"
CRNN_RESULTS_DIR = RESULTS_DIR / "crnn"


@dataclass
class TrainConfig:
    name: str = "default"
    augment: bool = True
    aug_kind: str = "full"           # full | geometric | photometric (do ablacji, gdy augment=True)
    train_fraction: float = 1.0      # część tablic treningowych (eksperyment z wielkością zbioru)
    img_height: int = 32             # wielokrotność 16 (4 poolingi po wysokości)
    img_width: int = 128             # wielokrotność 4; liczba kroków CTC = img_width / 4
    pad: float = 0.0                 # margines z lewej i prawej przed skalowaniem (ułamek szerokości)
    # architektura - mała sieć: przy ~500 obrazach większa (width 64, 2 warstwy LSTM) bardzo długo
    # stoi na płaskowyżu CTC (przewiduje same blanki) i nie zaczyna się uczyć
    width: int = 32                  # kanały pierwszego bloku (dalej 2x i 4x)
    conv_blocks: int = 4             # liczba bloków konwolucyjnych (2-4, patrz crnn/model.py)
    lstm_hidden: int = 128
    lstm_layers: int = 1
    dropout: float = 0.2
    # optymalizacja
    epochs: int = 150
    batch_size: int = 16             # więcej kroków na epokę - szybsze wyjście z płaskowyżu
    lr: float = 1e-3                 # maksymalny LR w harmonogramie OneCycle
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    min_epochs: int = 60             # przed tą epoką bez early stoppingu (start CTC bywa powolny)
    patience: int = 30
    seed: int = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ctc_loss(criterion: nn.CTCLoss, logits: torch.Tensor, targets, target_lengths) -> torch.Tensor:
    """logits B x T x C -> CTCLoss oczekuje log-prawdopodobieństw T x B x C."""
    log_probs = logits.log_softmax(2).permute(1, 0, 2)
    input_lengths = torch.full((logits.size(0),), logits.size(1), dtype=torch.long)
    return criterion(log_probs, targets, input_lengths, target_lengths)


def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip: float = 5.0, scheduler=None) -> dict:
    """Jedna epoka treningu (gdy podano optimizer) albo ewaluacji.

    Zwraca średnią stratę oraz dokładność tablic i CER przy dekodowaniu greedy.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, n, preds, labels = 0.0, 0, [], []

    with torch.set_grad_enabled(training):
        for images, targets, target_lengths, texts in loader:
            logits = model(images.to(device))
            loss = ctc_loss(criterion, logits.float().cpu(), targets, target_lengths)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()          # OneCycle - krok po każdym batchu

            total_loss += loss.item() * len(texts)
            n += len(texts)
            preds += greedy_decode(logits.detach())[0]
            labels += texts

    return {"loss": total_loss / n, "plate_acc": plate_accuracy(preds, labels), "cer": cer(preds, labels)}


def train(config: TrainConfig, verbose: bool = True) -> dict:
    """Trenuje CRNN według konfiguracji, zapisuje najlepszy checkpoint i wykresy.

    Zwraca słownik z najlepszymi metrykami walidacyjnymi i ścieżką do checkpointu.
    """
    set_seed(config.seed)
    device = get_device()
    out_dir = CRNN_RESULTS_DIR / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{config.name}.pt"

    size = dict(height=config.img_height, width=config.img_width, pad=config.pad)
    train_ds = PlateDataset("train", train=config.augment, aug_kind=config.aug_kind,
                            fraction=config.train_fraction, seed=config.seed, **size)
    val_ds = PlateDataset("val", train=False, **size)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, collate_fn=collate,
                              generator=generator)
    val_loader = DataLoader(val_ds, batch_size=128, collate_fn=collate)

    model = build_model(config, NUM_CLASSES).to(device)
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # OneCycle: rozgrzewka, potem łagodne wygaszanie. Nie ReduceLROnPlateau - na płaskowyżu CTC
    # (CER ~1 przez wiele epok) obcinałby LR, zanim sieć w ogóle zacznie się uczyć.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=config.lr, pct_start=0.1,
                                                    total_steps=config.epochs * len(train_loader))

    if verbose:
        print(f"[{config.name}] urządzenie: {device}, parametrów: {count_parameters(model):,}, "
              f"train: {len(train_ds)}, val: {len(val_ds)}")

    history, best, stale = [], None, 0
    start = time.time()
    for epoch in range(1, config.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, config.grad_clip, scheduler)
        va = run_epoch(model, val_loader, criterion, device)

        history.append({"epoch": epoch, "train_loss": tr["loss"], "train_plate_acc": tr["plate_acc"],
                        "train_cer": tr["cer"], "val_loss": va["loss"], "val_plate_acc": va["plate_acc"],
                        "val_cer": va["cer"], "lr": optimizer.param_groups[0]["lr"]})

        # Lepszy = wyższa dokładność tablic; przy remisie niższy CER, potem niższa strata
        key = (va["plate_acc"], -va["cer"], -va["loss"])
        improved = best is None or key > (best["val_plate_acc"], -best["val_cer"], -best["val_loss"])
        if improved:
            best = {"epoch": epoch, "val_plate_acc": va["plate_acc"], "val_cer": va["cer"], "val_loss": va["loss"]}
            save_checkpoint(checkpoint_path, model, config, best)
            stale = 0
        else:
            stale += 1

        if verbose:
            print(f"  epoka {epoch:3d}  train loss {tr['loss']:.3f} tablice {tr['plate_acc']:.3f} | "
                  f"val loss {va['loss']:.3f} tablice {va['plate_acc']:.3f} CER {va['cer']:.3f}"
                  f"{'  *' if improved else ''}")

        if epoch >= config.min_epochs and stale >= config.patience:
            if verbose:
                print(f"  early stopping: {config.patience} epok bez poprawy")
            break

    best["train_time_s"] = round(time.time() - start, 1)
    best["parameters"] = count_parameters(model)
    best["checkpoint"] = str(checkpoint_path)

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    plot_history(history, best["epoch"], out_dir / "training_curves.png", config.name)

    if verbose:
        print(f"[{config.name}] najlepsza epoka {best['epoch']}: tablice val {best['val_plate_acc']:.2%}, "
              f"CER {best['val_cer']:.3f}, czas {best['train_time_s']} s\n  checkpoint: {checkpoint_path}")
    return best


def plot_history(history: pd.DataFrame, best_epoch: int, path: Path, title: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train (z augmentacją)")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_title("Strata CTC")
    axes[0].set_yscale("log")
    axes[1].plot(history["epoch"], history["train_plate_acc"], label="train (z augmentacją i dropoutem)")
    axes[1].plot(history["epoch"], history["val_plate_acc"], label="val")
    axes[1].set_title("Dokładność całych tablic (greedy)")
    axes[1].set_ylim(0, 1)
    axes[2].plot(history["epoch"], history["train_cer"], label="train")
    axes[2].plot(history["epoch"], history["val_cer"], label="val")
    axes[2].set_title("CER")
    axes[2].set_ylim(0, min(1.0, history[["train_cer", "val_cer"]].values.max()))
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("epoka")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"CRNN {title} (przerywana linia = najlepsza epoka)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Trening CRNN (CNN + BiLSTM + CTC)")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        value = getattr(defaults, f.name)
        if isinstance(value, bool):
            parser.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name, action="store_false")
        else:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(value), default=value)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    config = parse_args()
    print(asdict(config))
    train(config)
