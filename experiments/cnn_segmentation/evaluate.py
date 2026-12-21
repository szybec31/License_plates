"""Ewaluacja CNN z segmentacją na dwóch poziomach (etap 3).

A. Sam klasyfikator - na wycinkach znaków z build_chars.py (chars_<split>.csv):
   dokładność, dokładność per klasa, macierz pomyłek.
B. Cały pipeline - segmentacja + CNN na WSZYSTKICH tablicach podziału (także tych, na których
   segmentacja się myli): metryki z common/metrics.py, analiza źródła błędów
   (segmentacja vs klasyfikacja), porównanie trybów "heuristic" i "rerank" oraz wyrocznia.

Szczegóły jednego przebiegu. Eksperymenty na wielu ziarnach: ablations.py, test: final_comparison.py.
Opcja --tune (tylko z --split val) stroi wagi ALPHA / BETA / GAMMA trybu rerank i zapisuje je w checkpoincie.

Wyniki: experiments/results/<zbiór>/cnn/<nazwa checkpointu>/
    classifier_<split>_per_class.csv, confusion_<split>.png,
    pipeline_<split>.csv (odczyt każdej tablicy), errors_<split>.png, summary_<split>.json

Przykłady:
    python experiments/cnn_segmentation/evaluate.py --dataset dataset --split val
    python experiments/cnn_segmentation/evaluate.py --checkpoint experiments/checkpoints/dataset/cnn/no_aug_seed1.pt
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from common.data import load_image, load_split
from common.metrics import evaluate as evaluate_strings
from cnn_segmentation.build_chars import CHARS_DIR, NOISE
from cnn_segmentation.dataset import CharDataset
from cnn_segmentation.evaluate_segmentation import draw_segmentation, save_grid
from cnn_segmentation.model import count_parameters, save_rerank_weights
from cnn_segmentation.predict import DEFAULT_CHECKPOINT, PlateReader, choose_variant
from cnn_segmentation.train import CNN_RESULTS_DIR, predict_dataset


# ---------------------------------------------------------------- A. klasyfikator na wycinkach

def evaluate_classifier(reader: PlateReader, split: str, out_dir: Path) -> dict | None:
    if not (CHARS_DIR / f"chars_{split}.csv").exists():
        print(f"Brak wycinków dla '{split}' (build_chars.py --splits {split}) - pomijam część A")
        return None

    ds = CharDataset(split, train=False, with_noise=NOISE in reader.classes)
    probs = predict_dataset(reader.model, ds, reader.device)
    pred = probs.argmax(1)
    true = ds.targets
    is_char = np.array([reader.classes[t] != NOISE for t in true])

    # Dokładność per klasa
    rows = []
    for k, name in enumerate(reader.classes):
        mask = true == k
        if mask.sum() == 0:
            continue
        wrong = pd.Series([reader.classes[p] for p in pred[mask] if p != k]).value_counts()
        rows.append({"class": name, "count": int(mask.sum()), "accuracy": float((pred[mask] == k).mean()),
                     "most_common_mistake": ", ".join(f"{c}({n})" for c, n in wrong.head(3).items())})
    per_class = pd.DataFrame(rows).sort_values("accuracy")
    per_class.to_csv(out_dir / f"classifier_{split}_per_class.csv", index=False)

    plot_confusion(true, pred, reader.classes, out_dir / f"confusion_{split}.png",
                   f"Macierz pomyłek klasyfikatora - wycinki {split}")

    confusions = pd.Series([f"{reader.classes[t]}->{reader.classes[p]}"
                            for t, p in zip(true, pred) if t != p]).value_counts().head(10)
    result = {
        "crops": int(len(ds)),
        "accuracy_all": float((pred == true).mean()),
        "accuracy_chars": float((pred[is_char] == true[is_char]).mean()),
        "noise_recall": float((pred[~is_char] == true[~is_char]).mean()) if (~is_char).any() else None,
        "top_confusions": confusions.to_dict(),
    }
    print(f"\n=== A. Klasyfikator na wycinkach ({split}) ===")
    print(f"wycinków: {result['crops']}, dokładność (znaki): {result['accuracy_chars']:.2%}, "
          f"(wszystkie klasy): {result['accuracy_all']:.2%}"
          + (f", noise rozpoznany: {result['noise_recall']:.2%}" if result["noise_recall"] is not None else ""))
    print("najgorsze klasy:\n" + per_class.head(8).to_string(index=False))
    print("najczęstsze pomyłki:", ", ".join(f"{k} ({v})" for k, v in confusions.items()))
    return result


def plot_confusion(true, pred, classes, path: Path, title: str):
    n = len(classes)
    matrix = np.zeros((n, n), int)
    np.add.at(matrix, (true, pred), 1)
    # Normalizacja wierszami: jaki odsetek znaków klasy X sieć uznała za Y
    norm = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(12, 11))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    labels = [c if c != NOISE else "∅" for c in classes]
    ax.set_xticks(range(n), labels)
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("przewidziana klasa")
    ax.set_ylabel("prawdziwa klasa")
    for i, j in zip(*np.nonzero(matrix)):
        if i != j:   # liczby tylko poza przekątną - to są pomyłki
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=7, color="red")
    ax.set_title(title + "  (kolor: odsetek wiersza, czerwone liczby: pomyłki, ∅ = noise)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- B. cały pipeline na tablicach

def read_all_variants(reader: PlateReader, split: str) -> tuple[pd.DataFrame, list, float]:
    """Dla każdej tablicy klasyfikuje wszystkie warianty - potem wybór wariantu jest już tani."""
    samples = load_split(split)
    readings = []
    start = time.time()
    for sample in tqdm(samples.itertuples(), total=len(samples), desc=f"Odczyt tablic ({split})"):
        readings.append(reader.read_variants(load_image(sample.filename)))
    ms_per_plate = (time.time() - start) * 1000 / len(samples)
    return samples, readings, ms_per_plate


def error_type(pred: str, label: str, n_boxes: int) -> str:
    """Źródło błędu odczytu jednej tablicy."""
    if pred == label:
        return "ok"
    if n_boxes != len(label):
        return "segmentacja"      # zła liczba ramek - klasyfikator nie miał szans
    if len(pred) != len(label):
        return "noise"            # ramek tyle co trzeba, ale CNN odrzucił któryś znak jako noise
    return "klasyfikacja"         # właściwa liczba znaków, ale któryś źle rozpoznany


def evaluate_pipeline(samples, readings, labels, mode, alpha, beta, gamma) -> tuple[dict, list]:
    chosen = [choose_variant(v, mode, alpha, beta, gamma) for v in readings]
    preds = [c.text for c in chosen]
    metrics = evaluate_strings(preds, labels)
    errors = pd.Series([error_type(p, t, len(c.segmentation.boxes))
                        for p, t, c in zip(preds, labels, chosen)]).value_counts()
    metrics["error_sources"] = {k: int(v) for k, v in errors.items()}
    metrics["top_confusions"] = [[f"{a}->{b}", n] for (a, b), n in metrics["top_confusions"]]
    return metrics, chosen


def tune_rerank(readings, labels, verbose: bool = True) -> tuple[float, float, float, pd.DataFrame]:
    """Przeszukanie siatki. Kryterium: dokładność tablic, przy remisie CER, potem mniejsze wagi
    (prostszy model - mniejsze ryzyko przeuczenia na małym zbiorze walidacyjnym)."""
    alphas = [0, 0.25, 0.5, 1, 2, 3, 4, 6, 10, 15, 20, 30, 50, 100]
    betas = [0, 0.25, 0.5, 1, 2, 4, 8]
    gammas = [0, 0.1, 0.2, 0.3, 0.5, 1]
    # Składniki oceny (patrz variant_score w predict.py) liczone raz - siatka jest wtedy szybka
    parts = [(np.array([v.segmentation.score for v in variants], dtype=float),
              np.array([v.confidence for v in variants]),
              np.array([v.noise_count for v in variants]),
              np.array([int(v.char_mask.sum()) for v in variants]),
              [v.text for v in variants]) for variants in readings]
    rows, cache = [], {}
    for alpha, beta, gamma in itertools.product(alphas, betas, gammas):
        preds = tuple(texts[int(np.argmax(np.where(chars > 0, score + alpha * conf - beta * noise + gamma * chars, -1e9)))]
                      for score, conf, noise, chars, texts in parts)
        if preds not in cache:
            cache[preds] = evaluate_strings(list(preds), labels)
        m = cache[preds]
        rows.append({"alpha": alpha, "beta": beta, "gamma": gamma,
                     "plate_accuracy": m["plate_accuracy"], "cer": m["cer"]})
    table = pd.DataFrame(rows)
    table["weights_sum"] = table["alpha"] + table["beta"] + table["gamma"]
    table = table.sort_values(["plate_accuracy", "cer", "weights_sum"], ascending=[False, True, True])
    if verbose:
        print("\n=== Strojenie trybu rerank (10 najlepszych) ===")
        print(table.head(10).to_string(index=False))
    best = table.iloc[0]
    return float(best["alpha"]), float(best["beta"]), float(best["gamma"]), table


def oracle_accuracy(readings, labels) -> float:
    """Odsetek tablic, dla których KTÓRYKOLWIEK z 16 wariantów daje poprawny odczyt - górna granica
    dla dowolnej metody wyboru wariantu przy tej segmentacji i tym klasyfikatorze."""
    return float(np.mean([any(v.text == t for v in variants) for variants, t in zip(readings, labels)]))


def save_error_grid(samples, chosen, labels, path: Path, limit: int = 60):
    cells = []
    for sample, c, label in zip(samples.itertuples(), chosen, labels):
        if c.text == label:
            continue
        boxes = [b for b, keep in zip(c.segmentation.boxes, c.char_mask) if keep]
        cells.append(draw_segmentation(load_image(sample.filename), boxes,
                                       f"{label} -> {c.text or '-'}  {c.segmentation.variant}", False))
        if len(cells) >= limit:
            break
    save_grid(cells, path)


def main():
    parser = argparse.ArgumentParser(description="Ewaluacja CNN z segmentacją")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--alpha", type=float, help="domyślnie wagi zapisane w checkpoincie")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--tune", action="store_true", help="dobierz ALPHA/BETA/GAMMA na val i zapisz w checkpoincie")
    args = parser.parse_args()
    if args.tune and args.split != "val":
        parser.error("--tune tylko z --split val")

    reader = PlateReader(args.checkpoint, device="cpu", alpha=args.alpha, beta=args.beta, gamma=args.gamma)
    args.alpha, args.beta, args.gamma = reader.alpha, reader.beta, reader.gamma
    out_dir = CNN_RESULTS_DIR / args.checkpoint.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {"checkpoint": str(args.checkpoint), "split": args.split,
               "parameters": count_parameters(reader.model)}
    summary["classifier"] = evaluate_classifier(reader, args.split, out_dir)

    samples, readings, ms_per_plate = read_all_variants(reader, args.split)
    labels = samples["label"].tolist()

    if args.tune:
        args.alpha, args.beta, args.gamma, table = tune_rerank(readings, labels)
        table.to_csv(out_dir / f"tune_rerank_{args.split}.csv", index=False)
        save_rerank_weights(args.checkpoint, args.alpha, args.beta, args.gamma)
        print(f"Najlepsze: ALPHA={args.alpha}, BETA={args.beta}, GAMMA={args.gamma} (zapisane w checkpoincie)")

    summary["ms_per_plate_cpu"] = round(ms_per_plate, 1)
    summary["rerank_weights"] = {"alpha": args.alpha, "beta": args.beta, "gamma": args.gamma}
    summary["oracle_plate_accuracy"] = oracle_accuracy(readings, labels)

    print(f"\n=== B. Cały pipeline na tablicach ({args.split}: {len(labels)} obrazów) ===")
    table = samples[["filename", "label"]].copy()
    for mode in ["heuristic", "rerank"]:
        metrics, chosen = evaluate_pipeline(samples, readings, labels, mode, args.alpha, args.beta, args.gamma)
        summary[mode] = metrics
        table[f"pred_{mode}"] = [c.text for c in chosen]
        table[f"variant_{mode}"] = [c.segmentation.variant for c in chosen]
        table[f"boxes_{mode}"] = [len(c.segmentation.boxes) for c in chosen]
        table[f"error_{mode}"] = [error_type(c.text, t, len(c.segmentation.boxes)) for c, t in zip(chosen, labels)]
        print(f"[{mode:9s}] dokładność tablic {metrics['plate_accuracy']:.2%}  CER {metrics['cer']:.3f}  "
              f"dokładność długości {metrics['length_accuracy']:.2%}  źródła błędów {metrics['error_sources']}")
        print(f"            pomyłki: {metrics['top_confusions']}")
        if mode == "rerank":
            save_error_grid(samples, chosen, labels, out_dir / f"errors_{args.split}.png")

    print(f"[wyrocznia] dokładność tablic {summary['oracle_plate_accuracy']:.2%} "
          f"(któryś z 16 wariantów daje poprawny odczyt)")
    print(f"czas: {ms_per_plate:.0f} ms na tablicę (CPU, 16 wariantów)")

    table.to_csv(out_dir / f"pipeline_{args.split}.csv", index=False)
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                        encoding="utf-8")
    print(f"\nWyniki: {out_dir}")


if __name__ == "__main__":
    main()
