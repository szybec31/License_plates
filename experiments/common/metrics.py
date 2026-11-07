from collections import Counter


def edit_distance(a: str, b: str) -> int:
    """Odległość Levenshteina (wstawienie, usunięcie, zamiana)."""
    prev = list(range(len(b) + 1))

    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            ))
        prev = curr

    return prev[-1]


def cer(predictions: list[str], labels: list[str]) -> float:
    """Character Error Rate: suma odległości edycyjnych / suma długości etykiet."""
    errors = sum(edit_distance(p, t) for p, t in zip(predictions, labels))
    return errors / sum(len(t) for t in labels)


def plate_accuracy(predictions: list[str], labels: list[str]) -> float:
    """Odsetek tablic odczytanych w całości poprawnie."""
    return sum(p == t for p, t in zip(predictions, labels)) / len(labels)


def char_confusions(predictions: list[str], labels: list[str]) -> Counter:
    """Pomyłki (prawdziwy, przewidziany) dla par o równej długości, porównywane pozycja po pozycji."""
    confusions = Counter()

    for p, t in zip(predictions, labels):
        if len(p) != len(t):
            continue
        confusions.update((ct, cp) for ct, cp in zip(t, p) if ct != cp)

    return confusions


def evaluate(predictions: list[str], labels: list[str]) -> dict:
    """Zestaw metryk wspólny dla wszystkich eksperymentów."""
    if len(predictions) != len(labels):
        raise ValueError("Liczba predykcji różni się od liczby etykiet")

    return {
        "n": len(labels),
        "plate_accuracy": plate_accuracy(predictions, labels),
        "cer": cer(predictions, labels),
        "length_accuracy": sum(len(p) == len(t) for p, t in zip(predictions, labels)) / len(labels),
        "top_confusions": char_confusions(predictions, labels).most_common(10),
    }
