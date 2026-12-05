# License Plate Recognition

Projekt rozpoznawania numerów tablic rejestracyjnych z wykorzystaniem sieci neuronowych. Do przeprowadzenia eksperymentów wykorzystano gotowy zbiór danych z strony [Kaggle](https://www.kaggle.com/datasets/abdelhamidzakaria/european-license-plates-dataset?select=dataset_final).
Aplikacja składa się z backendu udostępniającego API oraz frontendu umożliwiającego interakcję z systemem przez przeglądarkę.

## Wymagania

- Git
- Python 3.12
- Node.js i npm

## 1. Pobranie projektu

```bash
git clone https://github.com/szybec31/License_plates.git
cd License_plates
```

## 2. Backend — FastAPI

W terminalu, w katalogu głównym projektu:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

Backend: http://127.0.0.1:8000

Dokumentacja API: http://127.0.0.1:8000/docs

## 3. Frontend — React

Otwórz drugi terminal w katalogu głównym projektu:

```powershell
cd frontend
npm install
npm run dev
```

Frontend: http://localhost:5173

## Uwagi

- Backend i frontend uruchamiaj w osobnych terminalach.
- Do zatrzymania serwera użyj `Ctrl + C`.
- Środowisko `.venv` jest lokalne i nie znajduje się w repozytorium.


## Część właściwa - sieci neuronowe i eksperymenty:

1. Umieszczenie wszystkich zdjęć w jednym folderze `dataset` nie widoczny na repozytorium. Niektóre numery tablic się powtarzają (są przybliżone, innym tle, przednia i tylna, inny kąt). Numer tablicy jest w nazwie pliku obrazu. Operacja przeniesienia zdjęć spowodowała dodanie końcówek np. _1 do nazw plików.
2. Sprawdzenie czy przypadkiem w zbiorze danych nie znajduje się dokładnie to samo zdjęcie. W celu sprawdzenia tego każde zdjęcie ma utworzony hash, który jest z każdym porównywany (nie znaleziono takich przypadków). Wykonuje to plik `check_duplicates.py`
3. Utworzono funkcję tworzącą wstępną tabelę danych, która zawiera następujące kolumny `read_data.py`:
- image - odczytane zdjęcie przechowywane jako tablica
- filename - pełna nazwa pliku z rozszerzeniem
- has_suffix - pole wykrywające obrazy o tym samym numerze tablicy (0 - brak).
- label - numer tablicy rejestracyjnej odczytanej z nazwy pliku.

### Model 2 - CRNN (CNN + BiLSTM + CTC), katalog `experiments/crnn/`

Cała tablica (skala szarości) skalowana do 32x128. Warstwy konwolucyjne zmniejszają wysokość do 1, a 32 kolumny obrazu tworzą sekwencję dla dwukierunkowego LSTM. Uczenie funkcją CTC wyłącznie na tekście całej tablicy - bez etykiet pojedynczych znaków i bez segmentacji. Ze względu na mały zbiór (516 obrazów treningowych) stosowana jest augmentacja: perspektywa, przekształcenia afiniczne, rozmycie, jasność/kontrast, szum, erozja/dylatacja, odwrócenie jasności. Odczyt: dekodowanie greedy CTC. Ewaluacja metrykami z etapu 0 (`common/metrics.py`) na tym samym podziale co model CNN.

| Plik | Zadanie |
|---|---|
| `dataset.py` | wczytanie i skalowanie tablic, augmentacja, kodowanie etykiet dla CTC |
| `model.py` | architektura CRNN, dekodowanie greedy CTC, zapis / odczyt checkpointu |
| `train.py` | trening (CTC, AdamW, harmonogram OneCycle, early stopping na dokładności tablic val) |
| `evaluate.py` | metryki na wybranym podziale, odczyt każdej tablicy, siatka błędów |
| `predict.py` | odczyt pojedynczych obrazów (`CRNNReader` do użycia w kodzie) |
| `ablations.py` | warianty konfiguracji: ziarna, bez augmentacji, bez BiLSTM, rozmiar wejścia |

**Wymagania:** środowisko z `requirements-ml.txt`, obrazy w `dataset/` i podział w `experiments/splits/` (`make_split.py`). Kroki z modelu CNN (segmentacja, wycinki znaków) nie są potrzebne. Wszystkie komendy uruchamiamy z katalogu głównego repozytorium.

**1. Podgląd danych i augmentacji** (opcjonalnie)

```powershell
python experiments/crnn/dataset.py
```
Wypisuje liczność podziałów i zapisuje `experiments/results/crnn/augmentation.png` (pierwsza kolumna - oryginał, kolejne - losowe augmentacje).

**2. Trening** (~10 min na CPU)

```powershell
python experiments/crnn/train.py
```
- `experiments/checkpoints/crnn/final.pt` - najlepszy model (poza gitem),
- `experiments/results/crnn/final/history.csv`, `training_curves.png` - przebieg treningu.

Przez pierwsze ~30-40 epok strata stoi w miejscu, a dokładność wynosi 0 (typowy "płaskowyż" CTC, sieć przewiduje same puste symbole) - to normalne, early stopping nie działa przed epoką `--min-epochs` (60). Dokładność "train" w logu liczona jest z augmentacją i dropoutem, więc jest zaniżona; dokładność na czystych obrazach treningowych daje `evaluate.py --split train`.

Każdy parametr konfiguracji można zmienić z linii poleceń (`--nazwa-parametru`, dla wartości logicznych `--no-...`), np.:

```powershell
python experiments/crnn/train.py --name w192 --img-width 192 --pad 0.04
python experiments/crnn/train.py --name no_aug --no-augment
```
Najważniejsze parametry: `--img-height` (wielokrotność 16) i `--img-width` (wielokrotność 4) - rozmiar wejścia, `--pad` - margines z lewej i prawej przed skalowaniem, `--width` - liczba kanałów CNN, `--lstm-hidden`, `--lstm-layers` (0 = bez BiLSTM), `--epochs`, `--patience`, `--seed`. Rozmiar wejścia zapisywany jest w checkpoincie, więc ewaluacja i odczyt dopasowują się automatycznie.

**3. Ewaluacja**

```powershell
python experiments/crnn/evaluate.py --split val
python experiments/crnn/evaluate.py --split test
python experiments/crnn/evaluate.py --split train    # luka train/val = przeuczenie
```
Dla innego modelu: `--checkpoint experiments/checkpoints/crnn/<nazwa>.pt`. Wyniki w `experiments/results/crnn/<nazwa>/`:
- `summary_<split>.json` - dokładność tablic, CER, dokładność długości, najczęstsze pomyłki znaków, czas na tablicę, średnia pewność poprawnych i błędnych odczytów,
- `predictions_<split>.csv` - etykieta, odczyt, pewność i odległość edycyjna dla każdej tablicy,
- `errors_<split>.png` - błędnie odczytane tablice (`etykieta > odczyt`).

Jeżeli istnieje `experiments/results/cnn/final/summary_<split>.json` (`cnn_segmentation/evaluate.py`), wypisywana jest tabela z wynikami obu modeli obok siebie.

**4. Ablacje** (~1,5-2 h na CPU)

```powershell
python experiments/crnn/ablations.py
python experiments/crnn/ablations.py --only base no_aug     # wybrane warianty
python experiments/crnn/ablations.py --skip-existing        # bez ponownego treningu
```
Każdy wariant to konfiguracja domyślna z jedną zmianą (nazwa bazowa `base`, więc `final.pt` nie jest nadpisywany). Dla każdego liczone są metryki na val i dokładność na czystym zbiorze train. Wynik: `experiments/results/crnn/ablations.csv`. Warianty `base_seed1` / `base_seed2` pokazują rozrzut wyników przy samej zmianie ziarna - mniejsze różnice między wariantami nie są istotne (przy 106 tablicach val jedna tablica to ~0,9 p.p.).

**5. Odczyt pojedynczego obrazu**

```powershell
python experiments/crnn/predict.py dataset/0310CRG.png
```

**Uwaga metodyczna:** konfigurację (rozmiar wejścia, warianty z ablacji) wybieramy na podstawie wyników na **val**. Zbiór **test** uruchamiamy tylko dla wybranego modelu - wybór na teście zawyżyłby wynik. Wybrany wariant można wytrenować ponownie z `--name final`, żeby stał się modelem domyślnym.
