"""Wybór urządzenia obliczeniowego: opcja --device auto | cpu | gpu.

    python experiments/cnn_segmentation/ablations.py --dataset dataset --device gpu

Domyślne ustawienie na stałe zmienia się w jednym miejscu: DEFAULT_DEVICE poniżej.
"""
import sys

import torch


DEFAULT_DEVICE = "auto"        # "auto" (GPU, jeżeli jest dostępne) | "cpu" | "gpu" (karta NVIDIA)

DEVICES = ("auto", "cpu", "gpu")


def _selected_device() -> str:
    """Opcja --device z sys.argv (usuwana stamtąd, tak jak --dataset w data.py)."""
    name = DEFAULT_DEVICE
    for i, arg in enumerate(sys.argv):
        if arg == "--device":
            if i + 1 >= len(sys.argv):
                raise SystemExit(f"--device wymaga wartości: {', '.join(DEVICES)}")
            name = sys.argv[i + 1]
            del sys.argv[i:i + 2]
            break
        if arg.startswith("--device="):
            name = arg.split("=", 1)[1]
            del sys.argv[i]
            break
    if name not in DEVICES:
        raise SystemExit(f"Nieznane urządzenie '{name}', dostępne: {', '.join(DEVICES)}")
    if name == "gpu" and not torch.cuda.is_available():
        raise SystemExit(f"Wybrano GPU, ale PyTorch {torch.__version__} go nie widzi. "
                         "Instalacja wersji z CUDA: README, sekcja \"CPU czy GPU\".")
    return name


DEVICE_NAME = _selected_device()


def get_device() -> torch.device:
    use_gpu = DEVICE_NAME == "gpu" or (DEVICE_NAME == "auto" and torch.cuda.is_available())
    return torch.device("cuda" if use_gpu else "cpu")


def describe_device() -> str:
    device = get_device()
    return f"GPU ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "CPU"
