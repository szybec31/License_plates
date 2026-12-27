"""Wspólna obsługa eksperymentów powtarzanych na wielu ziarnach losowania (CNN i CRNN).

Zasada: dla każdego ziarna uczone są po kolei wszystkie wybrane warianty, potem następne ziarno.
Wynikiem wariantu jest średnia i odchylenie standardowe (z próby, n-1) po ziarnach. Różnica względem
wariantu odniesienia liczona jest PARAMI - na tych samych ziarnach.

Każdy ukończony przebieg zapisuje result.json (konfiguracja, odcisk podziału danych, metryki).
Ponowne uruchomienie pomija przebiegi ukończone z tą samą konfiguracją i tymi samymi danymi, więc
przerwane obliczenia można wznowić tą samą komendą. --force uczy wszystko od nowa.

Wyniki: experiments/results/<zbiór>/<model>/
    <wariant>_seed<k>/result.json  - pojedynczy przebieg,
    ablations_runs.csv             - wszystkie przebiegi (wiersz = wariant i ziarno),
    ablations.csv                  - średnia i odchylenie dla każdego wariantu.
"""
import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from common.data import DATASET_NAME, RESULTS_DIR, SPLITS_DIR


DEFAULT_SEEDS = [10, 100, 1000]
SMOKE_EPOCHS = 2


@dataclass
class Variant:
    group: str                 # "ablation" (usunięty / zastąpiony element) albo "experiment" (inny parametr)
    description: str
    config: Any                # TrainConfig danego modelu (nazwa i ziarno są uzupełniane automatycznie)
    reference: str = "base"    # wariant, od którego ten różni się jedną zmianą
    main: bool = False         # należy do podstawowego zestawu (uruchamianego domyślnie)


def data_fingerprint() -> str:
    """Odcisk podziału (pliki i etykiety) - wykrywa wyniki policzone na innych danych."""
    digest = hashlib.sha256(DATASET_NAME.encode())
    for split in ("train", "val", "test"):
        path = SPLITS_DIR / f"{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Brak pliku {path}, uruchom najpierw make_split.py --dataset {DATASET_NAME}")
        digest.update(path.read_text(encoding="utf-8").encode())
    return digest.hexdigest()[:16]


def run_name(variant: str, seed: int, smoke: bool = False) -> str:
    return f"{'smoke_' if smoke else ''}{variant}_seed{seed}"


def result_path(model: str, name: str) -> Path:
    return RESULTS_DIR / model / name / "result.json"


def save_result(model: str, config, metrics: dict):
    from common.device import describe_device

    path = result_path(model, config.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": DATASET_NAME, "fingerprint": data_fingerprint(), "config": asdict(config),
               "device": describe_device(), "metrics": metrics}
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_result(model: str, config) -> dict | None:
    """Metryki ukończonego przebiegu albo None (brak wyniku, inna konfiguracja lub inne dane)."""
    path = result_path(model, config.name)
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    # pole dodane do konfiguracji później, z wartością domyślną, nie unieważnia ukończonych przebiegów
    defaults = {f.name: f.default for f in fields(config)}
    current = {k: v for k, v in asdict(config).items() if k in saved["config"] or v != defaults[k]}
    if saved["config"] != current or saved["fingerprint"] != data_fingerprint():
        return None
    return saved["metrics"]


def require_finished(model: str, name: str):
    """Przerywa z czytelnym komunikatem, gdy przebieg nie został ukończony na obecnych danych."""
    path = result_path(model, name)
    if not path.exists():
        raise SystemExit(f"Brak ukończonego przebiegu {model}/{name} dla zbioru '{DATASET_NAME}' ({path}).\n"
                         f"Uruchom najpierw ablations.py dla tego modelu, wariantu i ziarna.")
    if json.loads(path.read_text(encoding="utf-8"))["fingerprint"] != data_fingerprint():
        raise SystemExit(f"Przebieg {model}/{name} policzono na innym podziale danych - uruchom go ponownie.")


def parse_args(description: str, variants: dict[str, Variant]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="zbiór danych: --dataset dataset | dataset_old (domyślnie dataset)\n"
               "urządzenie: --device auto | cpu | gpu (domyślnie z common/device.py)\n\n"
               "warianty (* = zestaw podstawowy):\n" + "\n".join(
            f"  {name:16s}{'*' if v.main or name == 'base' else ' '} [{v.group}] {v.description}"
            for name, v in variants.items()))
    parser.add_argument("--only", nargs="+", choices=list(variants), metavar="WARIANT",
                        help="tylko wybrane warianty (każdy na wszystkich ziarnach)")
    parser.add_argument("--group", choices=["main", "all", "ablation", "experiment"], default="main",
                        help="main: zestaw podstawowy (domyślnie), all: wszystkie warianty, "
                             "ablation / experiment: tylko ablacje / tylko pozostałe eksperymenty (base jest zawsze)")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--force", action="store_true", help="ucz ponownie także ukończone przebiegi")
    parser.add_argument("--summary", action="store_true", help="tylko przelicz tabele z gotowych wyników")
    parser.add_argument("--smoke", action="store_true",
                        help=f"szybka próba działania: {SMOKE_EPOCHS} epoki, 1 ziarno, osobne nazwy plików")
    return parser.parse_args()


def run_all(model: str, variants: dict[str, Variant], args: argparse.Namespace, checkpoint_dir: Path,
            run_one: Callable[[Any], dict], metrics: list[str], main_metric: str,
            adapt: Callable[[Any, bool], Any] = lambda config, smoke: config,
            prepare_seed: Callable[[int, bool, bool], None] | None = None):
    """Uruchamia wybrane warianty na wszystkich ziarnach i zapisuje tabele.

    run_one(config) uczy i ocenia jeden przebieg. adapt(config, smoke) uzupełnia konfigurację zależną
    od ziarna. prepare_seed(seed, smoke, force) przygotowuje dane zależne od ziarna (potrzebne CNN).
    """
    def config_for(variant: str, seed: int):
        config = replace(variants[variant].config, name=run_name(variant, seed, args.smoke), seed=seed)
        if args.smoke:
            config = replace(config, epochs=SMOKE_EPOCHS)
        return adapt(config, args.smoke)

    if args.only:
        selected = args.only
    elif args.group == "main":
        selected = [n for n, v in variants.items() if n == "base" or v.main]
    else:
        selected = [n for n, v in variants.items() if n == "base" or args.group in ("all", v.group)]
    seeds = args.seeds[:1] if args.smoke else list(dict.fromkeys(args.seeds))
    print(f"Zbiór: {DATASET_NAME} | model: {model} | ziarna: {seeds} | warianty: {selected}", flush=True)

    if not args.summary:
        from common.device import describe_device
        print(f"Trening na: {describe_device()}", flush=True)
        total, k = len(seeds) * len(selected), 0
        for seed in seeds:
            prepared = False
            for variant in selected:
                k += 1
                config = config_for(variant, seed)
                done = (checkpoint_dir / f"{config.name}.pt").exists() and load_result(model, config) is not None
                if done and not args.force:
                    print(f"[{k}/{total}] {config.name}: gotowe - pomijam", flush=True)
                    continue
                if prepare_seed is not None and not prepared:
                    prepare_seed(seed, args.smoke, args.force)
                    prepared = True
                print(f"[{k}/{total}] {config.name}: trening", flush=True)
                result_path(model, config.name).unlink(missing_ok=True)   # stary wynik przestaje obowiązywać
                row = run_one(config)
                save_result(model, config, row)
                print("    " + "  ".join(f"{m}={row[m]:.4f}" for m in metrics if row.get(m) is not None), flush=True)

    # Tabele ze WSZYSTKICH ukończonych przebiegów, także z wcześniejszych uruchomień (--only, inne ziarna)
    rows = []
    for variant in variants:
        folder = RESULTS_DIR / model
        for path in sorted(folder.glob(f"{run_name(variant, 0, args.smoke)[:-1]}*/result.json")):
            match = re.search(r"_seed(\d+)$", path.parent.name)
            if match is None:
                continue
            seed = int(match.group(1))
            row = load_result(model, config_for(variant, seed))
            if row is not None:
                rows.append({"variant": variant, "seed": seed, **row})
    if not rows:
        print("Brak ukończonych przebiegów.")
        return

    prefix = "smoke_" if args.smoke else ""
    runs = pd.DataFrame(rows)
    runs.to_csv(RESULTS_DIR / model / f"{prefix}ablations_runs.csv", index=False)
    table = summarize(runs, variants, metrics, main_metric)
    path = RESULTS_DIR / model / f"{prefix}ablations.csv"
    table.to_csv(path, index=False)
    print_summary(table, metrics, main_metric)
    print(f"\nWyniki: {path}")


def paired_difference(a: pd.Series, b: pd.Series) -> dict:
    """Różnica b - a na wspólnych indeksach (ziarnach): średnia, odchylenie, sparowany test t."""
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return {"delta": np.nan, "delta_std": np.nan, "p_value": np.nan, "paired_seeds": 0}
    diff = b.loc[common] - a.loc[common]
    std = diff.std(ddof=1) if len(common) > 1 else np.nan
    p = float(ttest_rel(b.loc[common], a.loc[common]).pvalue) if len(common) > 1 and std > 1e-12 else np.nan
    return {"delta": diff.mean(), "delta_std": std, "p_value": p, "paired_seeds": len(common)}


def summarize(runs: pd.DataFrame, variants: dict[str, Variant], metrics: list[str], main_metric: str) -> pd.DataFrame:
    by_variant = {name: part.set_index("seed") for name, part in runs.groupby("variant")}
    rows = []
    for name, variant in variants.items():
        if name not in by_variant:
            continue
        part = by_variant[name]
        row = {"variant": name, "group": variant.group, "description": variant.description, "seeds": len(part)}
        for metric in metrics:
            row[f"{metric}_mean"] = part[metric].mean()
            row[f"{metric}_std"] = part[metric].std(ddof=1)
        if name != variant.reference:
            row["reference"] = variant.reference
            if variant.reference in by_variant:
                row.update(paired_difference(by_variant[variant.reference][main_metric], part[main_metric]))
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(mean: float, std: float, percent: bool = True) -> str:
    scale, digits = (100, 1) if percent else (1, 3)
    text = f"{mean * scale:.{digits}f}"
    return text if pd.isna(std) else f"{text} ± {std * scale:.{digits}f}"


def print_summary(table: pd.DataFrame, metrics: list[str], main_metric: str):
    shown = table[["variant", "seeds"]].copy()
    for metric in metrics:
        percent = "cer" not in metric.split("_")
        shown[metric + (" [%]" if percent else "")] = [
            mean_std(m, s, percent) for m, s in zip(table[f"{metric}_mean"], table[f"{metric}_std"])]
    if "delta" in table:
        shown["odniesienie"] = table["reference"].fillna("-")
        shown["różnica [p.p.]"] = ["-" if pd.isna(d) else mean_std(d, s) for d, s in zip(table["delta"], table["delta_std"])]
        shown["p"] = ["-" if pd.isna(p) else f"{p:.3f}" for p in table["p_value"]]
    print("\n=== Średnia ± odchylenie standardowe po ziarnach ===")
    print(shown.to_string(index=False))
    print(f"różnica i p (sparowany test t po ziarnach) dotyczą metryki {main_metric}")
