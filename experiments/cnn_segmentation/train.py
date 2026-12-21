"""Trening CNN klasyfikującego pojedyncze znaki (etap 3).

Dane: wycinki z build_chars.py (data/chars/chars_train.csv / chars_val.csv) przez CharDataset.
Kryterium early stoppingu: dokładność na znakach walidacyjnych (bez klasy noise).

Wyniki:
- experiments/checkpoints/<zbiór>/cnn/<nazwa>.pt          - najlepszy model (poza gitem),
- experiments/results/<zbiór>/cnn/<nazwa>/history.csv     - przebieg treningu epoka po epoce,
- experiments/results/<zbiór>/cnn/<nazwa>/training_curves.png - wykresy loss / accuracy,
- experiments/results/<zbiór>/cnn/<nazwa>/hardest_train.png - wycinki treningowe z największą stratą
                                                            (kandydaci na złe etykiety).

To pojedynczy trening do prób. Eksperymenty na wielu ziarnach uruchamia ablations.py.

Przykłady:
    python experiments/cnn_segmentation/train.py --dataset dataset
    python experiments/cnn_segmentation/train.py --name no_aug --no-augment
"""
import argparse
import random
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from common.data import CHECKPOINTS_DIR, RESULTS_DIR
from cnn_segmentation.build_chars import CHARS_DIR, NOISE
from cnn_segmentation.dataset import CharDataset
from cnn_segmentation.model import build_model, count_parameters, save_checkpoint


CHECKPOINT_DIR = CHECKPOINTS_DIR / "cnn"
CNN_RESULTS_DIR = RESULTS_DIR / "cnn"


@dataclass
class TrainConfig:
    name: str = "default"
    # dane
    data: str = "chars"                # katalog w experiments/data/<zbiór>/: chars (build_chars.py)
                                       # albo chars_aligned_seed<k> (ablations.py)
    augment: bool = True               # augmentacja z dataset.py
    with_noise: bool = True            # 37. klasa "noise" (nie-znak)
    balancing: str = "weights"         # weights (ważona strata) | sampler (WeightedRandomSampler) | none
    # architektura
    blocks: int = 3
    width: int = 32
    convs_per_block: int = 2
    hidden: int = 256
    dropout: float = 0.3
    # optymalizacja
    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    patience: int = 15                 # early stopping: tyle epok bez poprawy -> koniec
    seed: int = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict_dataset(model: nn.Module, dataset: CharDataset, device, batch_size: int = 256) -> np.ndarray:
    """Prawdopodobieństwa klas (N x C) dla całego zbioru, bez augmentacji."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs = [torch.softmax(model(x.to(device)), dim=1).cpu() for x, _ in loader]
    return torch.cat(probs).numpy()


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float, float]:
    """Jedna epoka treningu (gdy podano optimizer) albo ewaluacji.

    Zwraca (średnia strata, dokładność na wszystkich klasach, dokładność tylko na znakach).
    """
    training = optimizer is not None
    model.train(training)
    noise_idx = loader.dataset.class_to_idx.get(NOISE, -1)

    total_loss, correct, n, char_correct, char_n = 0.0, 0, 0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            pred = logits.argmax(1)
            is_char = y != noise_idx
            total_loss += loss.item() * len(y)
            correct += (pred == y).sum().item()
            n += len(y)
            char_correct += ((pred == y) & is_char).sum().item()
            char_n += is_char.sum().item()

    return total_loss / n, correct / n, char_correct / max(char_n, 1)


def train(config: TrainConfig, verbose: bool = True) -> dict:
    """Trenuje model według konfiguracji, zapisuje najlepszy checkpoint i wykresy.

    Zwraca słownik z najlepszymi metrykami walidacyjnymi i ścieżką do checkpointu.
    """
    set_seed(config.seed)
    device = get_device()
    out_dir = CNN_RESULTS_DIR / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = CHECKPOINT_DIR / f"{config.name}.pt"

    chars_dir = CHARS_DIR.parent / config.data
    train_ds = CharDataset("train", train=config.augment, with_noise=config.with_noise, chars_dir=chars_dir)
    val_ds = CharDataset("val", train=False, with_noise=config.with_noise, chars_dir=chars_dir)

    # Niezrównoważenie klas: albo wagi w funkcji straty, albo sampler - nie oba naraz
    weights = train_ds.class_weights().to(device) if config.balancing == "weights" else None
    sampler = train_ds.balanced_sampler() if config.balancing == "sampler" else None
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=sampler is None,
                              sampler=sampler, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=256)

    model = build_model(config, len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=config.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()      # walidacja bez wag - "prawdziwa" strata
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)

    if verbose:
        print(f"[{config.name}] urządzenie: {device}, parametrów: {count_parameters(model):,}, "
              f"train: {len(train_ds)}, val: {len(val_ds)}, klas: {len(train_ds.classes)}")

    history, best, stale = [], None, 0
    start = time.time()
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc, train_char_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc, val_char_acc = run_epoch(model, val_loader, val_criterion, device)
        scheduler.step(val_char_acc)

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc, "val_char_acc": val_char_acc,
                        "lr": optimizer.param_groups[0]["lr"]})

        # Lepszy = wyższa dokładność znaków; przy remisie niższa strata
        improved = best is None or (val_char_acc, -val_loss) > (best["val_char_acc"], -best["val_loss"])
        if improved:
            best = {"epoch": epoch, "val_char_acc": val_char_acc, "val_acc": val_acc, "val_loss": val_loss}
            save_checkpoint(checkpoint_path, model, config, train_ds.classes, best)
            stale = 0
        else:
            stale += 1

        if verbose:
            print(f"  epoka {epoch:3d}  train loss {train_loss:.3f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f} znaki {val_char_acc:.3f}"
                  f"{'  *' if improved else ''}")

        if stale >= config.patience:
            if verbose:
                print(f"  early stopping: {config.patience} epok bez poprawy")
            break

    best["train_time_s"] = round(time.time() - start, 1)
    best["parameters"] = count_parameters(model)
    best["checkpoint"] = str(checkpoint_path)

    history = pd.DataFrame(history)
    history.to_csv(out_dir / "history.csv", index=False)
    plot_history(history, best["epoch"], out_dir / "training_curves.png", config.name)
    save_hardest(checkpoint_path, out_dir / "hardest_train.png", device, chars_dir)

    if verbose:
        print(f"[{config.name}] najlepsza epoka {best['epoch']}: dokładność znaków val "
              f"{best['val_char_acc']:.2%}, czas {best['train_time_s']} s\n  checkpoint: {checkpoint_path}")
    return best


def plot_history(history: pd.DataFrame, best_epoch: int, path: Path, title: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history["epoch"], history["train_loss"], label="train (z augmentacją i wagami)")
    ax1.plot(history["epoch"], history["val_loss"], label="val")
    ax1.set_title("Funkcja straty")
    ax2.plot(history["epoch"], history["train_acc"], label="train")
    ax2.plot(history["epoch"], history["val_acc"], label="val (wszystkie klasy)")
    ax2.plot(history["epoch"], history["val_char_acc"], label="val (tylko znaki)")
    ax2.set_title("Dokładność")
    ax2.set_ylim(0.5, 1.0)
    for ax in (ax1, ax2):
        ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("epoka")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(f"{title} (przerywana linia = najlepsza epoka)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_hardest(checkpoint_path: Path, path: Path, device, chars_dir: Path = CHARS_DIR,
                 count: int = 60, cols: int = 12):
    """Siatka wycinków treningowych, na których najlepszy model ma największą stratę.

    To najlepsze miejsce do szukania błędów słabej etykietyzacji (np. "S" w klasie "L").
    Opis pod wycinkiem: etykieta -> predykcja.
    """
    from cnn_segmentation.model import load_checkpoint

    model, checkpoint = load_checkpoint(checkpoint_path, device)
    ds = CharDataset("train", train=False, with_noise=NOISE in checkpoint["classes"], chars_dir=chars_dir)
    probs = predict_dataset(model, ds, device)
    loss = -np.log(probs[np.arange(len(ds)), ds.targets] + 1e-9)
    order = np.argsort(-loss)[:count]

    cell, text_h = 64, 16
    rows = (len(order) + cols - 1) // cols
    grid = np.full((rows * (cell + text_h), cols * cell), 255, np.uint8)
    for k, i in enumerate(order):
        r, c = divmod(k, cols)
        crop = cv2.imread(str(chars_dir / ds.index.loc[i, "file"]), cv2.IMREAD_GRAYSCALE)
        y = r * (cell + text_h)
        grid[y:y + cell, c * cell:(c + 1) * cell] = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_NEAREST)
        true, pred = ds.classes[ds.targets[i]], ds.classes[probs[i].argmax()]
        cv2.putText(grid, f"{true[:2]}>{pred[:2]}", (c * cell + 2, y + cell + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
    cv2.imwrite(str(path), grid)

    pd.DataFrame({
        "file": ds.index.loc[order, "file"].values,
        "label": [ds.classes[t] for t in ds.targets[order]],
        "predicted": [ds.classes[p] for p in probs[order].argmax(1)],
        "loss": loss[order].round(3),
    }).to_csv(path.with_suffix(".csv"), index=False)


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Trening CNN do klasyfikacji znaków")
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        value = getattr(defaults, f.name)
        if isinstance(value, bool):
            # --no-augment, --no-with-noise itd.
            parser.add_argument(f"--no-{f.name.replace('_', '-')}", dest=f.name, action="store_false")
        else:
            parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(value), default=value)
    return TrainConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    config = parse_args()
    print(asdict(config))
    train(config)
