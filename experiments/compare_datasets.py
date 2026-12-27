"""Porównanie wyników na dataset_old (oryginalne etykiety) i dataset (poprawione etykiety).

Niczego nie uczy - czyta gotowe wyniki ablations.py i final_comparison.py obu zbiorów:

1. Walidacja: każdy wariant CNN i CRNN na obu zbiorach (średnia ± odchylenie, różnica parami po ziarnach).
2. Test: każdy model końcowy w trzech ujęciach:
   - old:       uczony i oceniany na starych etykietach,
   - old_fixed: uczony na starych etykietach, ale oceniany na POPRAWIONYCH,
   - new:       uczony i oceniany na poprawionych etykietach.
   Różnica new - old_fixed to wpływ czystszych danych uczących (ta sama miara dla obu modeli),
   a old_fixed - old to sam wpływ poprawy etykiet testowych na zmierzony wynik.

Wyniki: experiments/results/dataset_comparison/{val_cnn,val_crnn,test}.csv

    python experiments/compare_datasets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common.data import RESULTS_ROOT, SPLITS_ROOT
from common.experiments import mean_std, paired_difference
from common.metrics import plate_accuracy


OLD, NEW = "dataset_old", "dataset"
OUT_DIR = RESULTS_ROOT / "dataset_comparison"
VAL_METRIC = {"cnn": "rerank_plate_acc", "crnn": "val_plate_acc"}


def compare_val(model: str):
    paths = {d: RESULTS_ROOT / d / model / "ablations_runs.csv" for d in (OLD, NEW)}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"\n(pomijam walidację {model} - brak: {missing})")
        return
    metric = VAL_METRIC[model]
    runs = {d: pd.read_csv(p) for d, p in paths.items()}

    rows = []
    for variant in runs[NEW]["variant"].unique():
        old, new = (runs[d][runs[d]["variant"] == variant].set_index("seed")[metric] for d in (OLD, NEW))
        if old.empty:
            continue
        rows.append({"variant": variant, "old_mean": old.mean(), "old_std": old.std(ddof=1),
                     "new_mean": new.mean(), "new_std": new.std(ddof=1), **paired_difference(old, new)})
    if not rows:
        print(f"\n(pomijam walidację {model} - brak wspólnych wariantów)")
        return
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"val_{model}.csv", index=False)
    print(f"\n=== {model}: {metric} na val [%], średnia ± odchylenie po ziarnach ===")
    print(pd.DataFrame({
        "variant": table["variant"],
        OLD: [mean_std(m, s) for m, s in zip(table["old_mean"], table["old_std"])],
        NEW: [mean_std(m, s) for m, s in zip(table["new_mean"], table["new_std"])],
        "różnica [p.p.]": [mean_std(m, s) for m, s in zip(table["delta"], table["delta_std"])],
        "p": ["-" if pd.isna(p) else f"{p:.3f}" for p in table["p_value"]],
    }).to_string(index=False))


def compare_test():
    paths = {d: RESULTS_ROOT / d / "final_comparison" / "predictions_test.csv" for d in (OLD, NEW)}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"\n(pomijam test - brak: {missing})")
        return
    # keep_default_na=False: pusty odczyt modelu to pusty napis, a nie NaN
    preds = {d: pd.read_csv(p, dtype=str, keep_default_na=False) for d, p in paths.items()}
    mapping = pd.read_csv(SPLITS_ROOT / NEW / "mapping.csv", dtype=str, keep_default_na=False)
    fixed_label = {r.old_filename: r.label for r in mapping.itertuples() if r.old_filename}

    old = preds[OLD]
    lost = sorted(set(old["filename"]) - set(fixed_label))
    if lost:
        print(f"\nUwaga: obrazy testowe usunięte z {NEW}, pominięte w old_fixed: {lost}")
    old_fixed = old[old["filename"].isin(fixed_label)].copy()
    old_fixed["label"] = old_fixed["filename"].map(fixed_label)

    rows = []
    for model in preds[NEW]["model"].unique():
        variants = {d: preds[d].loc[preds[d]["model"] == model, "variant"].unique().tolist() for d in (OLD, NEW)}
        if variants[OLD] != variants[NEW]:
            print(f"\nUWAGA: {model} - różne warianty na zbiorach ({variants}), porównanie nie dotyczy samych etykiet")
        accuracy = {}
        for name, table in [("old", old), ("old_fixed", old_fixed), ("new", preds[NEW])]:
            part = table[table["model"] == model]
            accuracy[name] = pd.Series({seed: plate_accuracy(g["pred"].tolist(), g["label"].tolist())
                                        for seed, g in part.groupby("seed")}, dtype=float)
        if accuracy["old"].empty:
            continue
        row = {"model": model, "seeds": len(accuracy["new"])}
        for name, values in accuracy.items():
            row[f"{name}_mean"], row[f"{name}_std"] = values.mean(), values.std(ddof=1)
        row.update(paired_difference(accuracy["old_fixed"], accuracy["new"]))
        rows.append(row)
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "test.csv", index=False)
    print("\n=== Test: dokładność tablic [%], średnia ± odchylenie po ziarnach ===")
    print(pd.DataFrame({
        "model": table["model"],
        **{name: [mean_std(m, s) for m, s in zip(table[f"{name}_mean"], table[f"{name}_std"])]
           for name in ("old", "old_fixed", "new")},
        "new - old_fixed [p.p.]": [mean_std(m, s) for m, s in zip(table["delta"], table["delta_std"])],
        "p": ["-" if pd.isna(p) else f"{p:.3f}" for p in table["p_value"]],
    }).to_string(index=False))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for model in VAL_METRIC:
        compare_val(model)
    compare_test()
    print(f"\nWyniki: {OUT_DIR}")


if __name__ == "__main__":
    main()
