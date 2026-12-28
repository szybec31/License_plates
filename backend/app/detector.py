"""Miejsce na detekcję tablicy na zdjęciu całego auta (planowane: YOLO).

Obecne modele odczytu oczekują obrazu WYCIĘTEJ tablicy. Detektor ma znaleźć tablicę na większym zdjęciu,
a reszta aplikacji już to obsługuje: main.py wycina zwrócony prostokąt, przekazuje go do wybranego modelu
odczytu, a frontend rysuje ramkę detekcji.

Aby dodać YOLO, wystarczy:
1. wytrenować model i zapisać wagi (np. models/yolo_plates.pt),
2. napisać tu klasę z polem `name` i metodą `detect`,
3. zwrócić jej obiekt w load_detector().

Opcja "zdjęcie całego auta" w aplikacji odblokuje się sama.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    confidence: float


class PlateDetector(Protocol):
    name: str

    def detect(self, image_bgr: np.ndarray) -> Detection | None:
        """Najpewniejsza tablica (piksele obrazu wejściowego) albo None, gdy jej nie znaleziono."""


@lru_cache(maxsize=1)
def load_detector() -> PlateDetector | None:
    return None
