"""Tworzy stały podział na train / val / test wspólny dla wszystkich eksperymentów.

Podział odbywa się po etykiecie, a nie po pliku, żeby zdjęcia tej samej tablicy
(np. B121PHD i B121PHD_1) nie trafiły do różnych zbiorów.
"""
from sklearn.model_selection import train_test_split

from common.data import SPLITS_DIR, list_samples


SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15


def length_bucket(length: int) -> str:
    """Grupa długości etykiety używana do stratyfikacji."""
    if length <= 6:
        return "<=6"
    if length == 7:
        return "7"
    return ">=8"


def main():
    df = list_samples()

    # Jedna pozycja na unikalną tablicę
    labels = df.drop_duplicates("label")[["label", "length"]]
    strata = labels["length"].map(length_bucket)

    train_labels, rest_labels = train_test_split(
        labels["label"],
        test_size=VAL_SIZE + TEST_SIZE,
        stratify=strata,
        random_state=SEED,
    )
    val_labels, test_labels = train_test_split(
        rest_labels,
        test_size=TEST_SIZE / (VAL_SIZE + TEST_SIZE),
        stratify=strata.loc[rest_labels.index],
        random_state=SEED,
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for name, split_labels in [("train", train_labels), ("val", val_labels), ("test", test_labels)]:
        split = df[df["label"].isin(set(split_labels))]
        split.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        print(f"{name:>5}: {len(split):4d} obrazów, {split['label'].nunique():4d} tablic, "
              f"{split['length'].sum():5d} znaków")


if __name__ == "__main__":
    main()
