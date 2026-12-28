"""Modele odczytu tablic udostępniane przez API. Korzysta z kodu i checkpointów z katalogu experiments/."""
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "experiments"))

CHECKPOINTS = ROOT_DIR / "experiments" / "checkpoints"
# Starsze modele przechowywane w repozytorium: używane, gdy na komputerze nie ma wytrenowanych wariantów
FALLBACK = {"cnn": CHECKPOINTS / "cnn" / "final.pt", "crnn": CHECKPOINTS / "crnn" / "h48w192_e250.pt"}
DEFAULT_MODEL = {"cnn": "base", "crnn": "h48w192"}
REFERENCE_MODELS = ["cct-xs-v2-global-model", "cct-s-v2-global-model",
                    "global-plates-mobile-vit-v2-model", "european-plates-mobile-vit-v2-model"]


# Pierwszy odczyt po wczytaniu jest wolniejszy, więc robimy go od razu, poza pomiarem czasu
WARMUP = np.full((60, 240, 3), 128, np.uint8)


class UnknownModel(ValueError):
    pass


def checkpoints(method: str) -> dict[str, dict[int, Path]]:
    """Wariant -> ziarno -> plik. Bez prób smoke i modeli pośrednich uzgadniania etykiet."""
    found: dict[str, dict[int, Path]] = {}
    for path in (CHECKPOINTS / "dataset" / method).glob("*_seed*.pt"):
        match = re.fullmatch(r"(.+)_seed(\d+)", path.stem)
        if match and not match[1].startswith(("smoke_", "round")):
            found.setdefault(match[1], {})[int(match[2])] = path
    if not found and FALLBACK[method].exists():
        found["repo"] = {0: FALLBACK[method]}
    return found


def list_methods() -> list[dict]:
    methods = []
    for method in ("cnn", "crnn"):
        models = [{"id": name, "seeds": sorted(seeds)} for name, seeds in checkpoints(method).items()]
        models.sort(key=lambda m: (m["id"] != DEFAULT_MODEL[method], m["id"]))
        methods.append({"id": method, "available": bool(models), "models": models})
    methods.append({"id": "reference", "available": True,
                    "models": [{"id": name, "seeds": []} for name in REFERENCE_MODELS]})
    return methods


def find_checkpoint(method: str, model: str, seed: int | None) -> Path:
    seeds = checkpoints(method).get(model)
    if not seeds:
        raise UnknownModel(f"Nieznany model: {model}")
    if seed is None:
        seed = min(seeds)
    if seed not in seeds:
        raise UnknownModel(f"Model {model} nie ma ziarna {seed}")
    return seeds[seed]


@lru_cache(maxsize=8)
def load_cnn(path: Path):
    from cnn_segmentation.predict import PlateReader
    reader = PlateReader(path, device="cpu")
    reader.classify([WARMUP[:32, :32, 0]])
    return reader


@lru_cache(maxsize=8)
def load_crnn(path: Path):
    from crnn.predict import CRNNReader
    reader = CRNNReader(path, device="cpu")
    reader.read(WARMUP)
    return reader


@lru_cache(maxsize=4)
def load_reference(name: str):
    import onnxruntime as ort
    from fast_plate_ocr import LicensePlateRecognizer

    options = ort.SessionOptions()
    options.log_severity_level = 3
    recognizer = LicensePlateRecognizer(name, device="cpu", sess_options=options)
    recognizer.run_one(WARMUP if recognizer.config.image_color_mode == "rgb" else WARMUP[:, :, 0])
    return recognizer


def read_cnn(image: np.ndarray, model: str, seed: int | None, mode: str) -> dict:
    from cnn_segmentation.predict import choose_variant, variant_score

    reader = load_cnn(find_checkpoint("cnn", model, seed))
    weights = (reader.alpha, reader.beta, reader.gamma)
    start = time.perf_counter()
    variants = reader.read_variants(image)
    chosen = choose_variant(variants, mode, *weights)
    elapsed = time.perf_counter() - start

    mask = chosen.char_mask
    rows = [{"name": v.segmentation.variant, "text": v.text, "heuristic": round(v.segmentation.score, 2),
             "rerank": round(variant_score(v, *weights), 2) if v.char_mask.any() else None}
            for v in variants]
    return {
        "text": chosen.text,
        "chars": [{"char": c, "p": round(float(p), 4)} for c, p in zip(chosen.text, chosen.probs[mask].max(1))]
        if mask.any() else [],
        "boxes": [{"x": b.x, "y": b.y, "w": b.w, "h": b.h, "noise": not keep}
                  for b, keep in zip(chosen.segmentation.boxes, mask)],
        "variant": chosen.segmentation.variant, "variants": rows, "elapsed": elapsed,
    }


def read_crnn(image: np.ndarray, model: str, seed: int | None) -> dict:
    import torch
    from common.data import ALPHABET

    reader = load_crnn(find_checkpoint("crnn", model, seed))
    start = time.perf_counter()
    with torch.no_grad():
        probs = reader.model(reader.to_tensor(image).unsqueeze(0)).softmax(-1)[0]
    best, index = probs.max(-1)
    steps, chars, previous = [], [], 0
    for i, p in zip(index.tolist(), best.tolist()):
        char = ALPHABET[i - 1] if i else ""
        steps.append(char)
        if i and i != previous:
            chars.append({"char": char, "p": round(p, 4)})
        previous = i
    return {"text": "".join(c["char"] for c in chars), "chars": chars, "steps": steps,
            "elapsed": time.perf_counter() - start}


def read_reference(image: np.ndarray, model: str) -> dict:
    import cv2
    from common.data import ALPHABET

    if model not in REFERENCE_MODELS:
        raise UnknownModel(f"Nieznany model: {model}")
    recognizer = load_reference(model)
    code = cv2.COLOR_BGR2RGB if recognizer.config.image_color_mode == "rgb" else cv2.COLOR_BGR2GRAY
    start = time.perf_counter()
    result = recognizer.run_one(cv2.cvtColor(image, code), return_confidence=True)
    elapsed = time.perf_counter() - start
    chars = [{"char": c, "p": round(float(p), 4)}
             for c, p in zip(result.plate.upper(), result.char_probs) if c in ALPHABET]
    return {"text": "".join(c["char"] for c in chars), "chars": chars, "elapsed": elapsed}


def read_plate(image: np.ndarray, method: str, model: str, seed: int | None, mode: str) -> dict:
    if method == "cnn":
        result = read_cnn(image, model, seed, mode)
    elif method == "crnn":
        result = read_crnn(image, model, seed)
    elif method == "reference":
        result = read_reference(image, model)
    else:
        raise UnknownModel(f"Nieznana metoda: {method}")
    result["time_ms"] = round(result.pop("elapsed") * 1000, 1)
    return result
