"""Ablacje i eksperymenty CNN z segmentacją na wielu ziarnach (średnia ± odchylenie standardowe).

Dla każdego ziarna powtarzany jest CAŁY proces: round0 -> uzgodnienie etykiet -> round1 -> uzgodnienie ->
warianty. Każdy wariant różni się JEDNĄ zmianą od "base". Domyślnie uruchamiany jest zestaw podstawowy
(base, weak_labels, no_aug, no_noise) na 3 ziarnach; pozostałe: --group all albo --only. Dla każdego przebiegu:
1. trening (train.py),
2. dokładność znaków na wspólnym dla ziarna zbiorze wycinków val po uzgodnieniu etykiet,
3. strojenie wag rerank na val - osobno dla każdego przebiegu; wagi trafiają do checkpointu,
4. cały pipeline na wszystkich tablicach val: tryb heuristic, rerank oraz wyrocznia.

Porównanie kolumn heuristic i rerank to jednocześnie ablacja wyboru wariantu segmentacji przez sieć.
Dokładność rerank na val jest lekko optymistyczna (wagi strojone na val), jednakowo dla każdego wariantu.
Zbiór testowy NIE jest tu używany - służy do niego final_comparison.py.

    python experiments/cnn_segmentation/ablations.py --dataset dataset                     # zestaw podstawowy, 3 ziarna
    python experiments/cnn_segmentation/ablations.py --dataset dataset --group all         # wszystkie warianty
    python experiments/cnn_segmentation/ablations.py --dataset dataset --only base no_aug
    python experiments/cnn_segmentation/ablations.py --dataset dataset_old --group ablation
    python experiments/cnn_segmentation/ablations.py --dataset dataset --smoke             # szybka próba działania
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from common.data import RESULTS_DIR
from common.experiments import SMOKE_EPOCHS, Variant, data_fingerprint, parse_args, run_all, run_name
from cnn_segmentation.align_chars import align_split
from cnn_segmentation.build_chars import CHARS_DIR, NOISE, ensure_chars
from cnn_segmentation.dataset import CharDataset
from cnn_segmentation.evaluate import evaluate_pipeline, oracle_accuracy, read_all_variants, tune_rerank
from cnn_segmentation.model import save_rerank_weights
from cnn_segmentation.predict import PlateReader
from cnn_segmentation.train import CHECKPOINT_DIR, TrainConfig, predict_dataset, train


ALIGNED = "chars_aligned"             # zamieniane na katalog danego ziarna (chars_aligned_seed<k>)
BASE = TrainConfig(data=ALIGNED)

VARIANTS = {
    "base":            Variant("base", "konfiguracja odniesienia (uzgodnione etykiety, augmentacja, noise, wagi klas)", BASE),
    # ablacje - usunięty element
    "weak_labels":     Variant("ablation", "bez uzgadniania etykiet znaków", replace(BASE, data="chars"), main=True),
    "no_aug":          Variant("ablation", "bez augmentacji", replace(BASE, augment=False), main=True),
    "no_noise":        Variant("ablation", "bez klasy noise (36 klas)", replace(BASE, with_noise=False), main=True),
    "balance_none":    Variant("ablation", "bez ważenia klas", replace(BASE, balancing="none")),
    "no_dropout":      Variant("ablation", "bez dropoutu", replace(BASE, dropout=0.0)),
    "no_smoothing":    Variant("ablation", "bez label smoothing", replace(BASE, label_smoothing=0.0)),
    # eksperymenty - inne rozwiązanie / parametr
    "balance_sampler": Variant("experiment", "WeightedRandomSampler zamiast wag klas", replace(BASE, balancing="sampler")),
    "blocks2":         Variant("experiment", "2 bloki konwolucyjne zamiast 3", replace(BASE, blocks=2)),
    "convs1":          Variant("experiment", "1 konwolucja w bloku zamiast 2 (3 warstwy konw. zamiast 6)", replace(BASE, convs_per_block=1)),
    "blocks2_convs1":  Variant("experiment", "2 bloki po 1 konwolucji (2 warstwy konw.)", replace(BASE, blocks=2, convs_per_block=1),
                               reference="convs1"),
    "width16":         Variant("experiment", "węższa sieć (16-32-64 kanały)", replace(BASE, width=16)),
}

METRICS = ["rerank_plate_acc", "rerank_plate_acc_o0i1", "rerank_cer", "heuristic_plate_acc", "heuristic_cer",
           "oracle_plate_acc", "val_char_acc"]


def aligned_name(seed: int, smoke: bool) -> str:
    return run_name(ALIGNED, seed, smoke)


def adapt(config: TrainConfig, smoke: bool) -> TrainConfig:
    return replace(config, data=aligned_name(config.seed, smoke)) if config.data == ALIGNED else config


def prepare_seed(seed: int, smoke: bool, force: bool):
    """Pętla uzgadniania etykiet dla jednego ziarna: chars -> round0 -> round1 -> chars_aligned_seed<k>."""
    ensure_chars()
    target = CHARS_DIR.parent / aligned_name(seed, smoke)
    marker = target / "done.json"
    expected = {"fingerprint": data_fingerprint()}
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) == expected and not force:
        return
    marker.unlink(missing_ok=True)

    # W próbie działania sieć po 2 epokach jest niepewna - bez progu, żeby nie odrzucić wszystkich tablic
    min_prob = 1e-9 if smoke else 0.3
    data = "chars"
    for step in ("round0", "round1"):
        config = TrainConfig(name=run_name(step, seed, smoke), data=data, seed=seed)
        if smoke:
            config = replace(config, epochs=SMOKE_EPOCHS)
        print(f"  przygotowanie ziarna {seed}: {config.name}", flush=True)
        train(config, verbose=False)

        out_dir = target if step == "round1" else CHARS_DIR.parent / run_name("chars_round0", seed, smoke)
        reader = PlateReader(CHECKPOINT_DIR / f"{config.name}.pt", device="cpu")
        for split in ("train", "val"):
            align_split(reader, split, min_prob, 1, aligned_dir=out_dir,
                        review_dir=RESULTS_DIR / "cnn" / "alignment" / config.name)
        data = out_dir.name
    marker.write_text(json.dumps(expected), encoding="utf-8")


def char_accuracy(reader: PlateReader, chars_dir: Path) -> float:
    """Dokładność na wycinkach znaków val (bez klasy noise)."""
    ds = CharDataset("val", train=False, with_noise=NOISE in reader.classes, chars_dir=chars_dir)
    pred = predict_dataset(reader.model, ds, reader.device).argmax(1)
    is_char = np.array([reader.classes[t] != NOISE for t in ds.targets])
    return float((pred[is_char] == ds.targets[is_char]).mean())


def run_one(config: TrainConfig) -> dict:
    best = train(config, verbose=False)
    checkpoint = CHECKPOINT_DIR / f"{config.name}.pt"
    reader = PlateReader(checkpoint, device="cpu")
    samples, readings, _ = read_all_variants(reader, "val")
    labels = samples["label"].tolist()

    alpha, beta, gamma, _ = tune_rerank(readings, labels, verbose=False)
    save_rerank_weights(checkpoint, alpha, beta, gamma)

    row = {}
    for mode in ("heuristic", "rerank"):
        metrics, _ = evaluate_pipeline(samples, readings, labels, mode, alpha, beta, gamma)
        row[f"{mode}_plate_acc"] = metrics["plate_accuracy"]
        row[f"{mode}_plate_acc_o0i1"] = metrics["plate_accuracy_o0i1"]
        row[f"{mode}_cer"] = metrics["cer"]
    smoke = config.name.startswith("smoke_")
    row.update({"oracle_plate_acc": oracle_accuracy(readings, labels),
                "val_char_acc": char_accuracy(reader, CHARS_DIR.parent / aligned_name(config.seed, smoke)),
                "alpha": alpha, "beta": beta, "gamma": gamma, "best_epoch": best["epoch"],
                "parameters": best["parameters"], "train_time_s": best["train_time_s"]})
    return row


if __name__ == "__main__":
    run_all("cnn", VARIANTS, parse_args("Ablacje i eksperymenty CNN z segmentacją", VARIANTS), CHECKPOINT_DIR,
            run_one, METRICS, main_metric="rerank_plate_acc", adapt=adapt, prepare_seed=prepare_seed)
