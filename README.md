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

W dalszych etapach wczytywanie danych przejął wspólny moduł `experiments/common/data.py` (lista obrazów, etykiety, podział train/val/test), a metryki - `experiments/common/metrics.py`.

### Przygotowanie danych (wspólne dla wszystkich modeli)

Wszystkie komendy uruchamiamy z katalogu głównego repozytorium.

```powershell
python -m pip install -r requirements-ml.txt
python experiments/audit_dataset.py    # analiza zbioru -> experiments/results/audit/
python experiments/make_split.py       # stały podział po etykiecie -> experiments/splits/
```

### Model 1 - CNN z segmentacją, katalog `experiments/cnn_segmentation/`

Segmentacja tablicy na znaki klasycznymi metodami OpenCV (`segment.py`, 16 wariantów binaryzacji), a następnie klasyfikacja każdego wycinka 32x32 małą siecią konwolucyjną (36 znaków + klasa `noise`). Tryb `rerank` wybiera wariant segmentacji, dla którego sieć jest najbardziej pewna; wagi ALPHA / BETA / GAMMA w `predict.py` dobrano na val (`evaluate.py --tune`) dla checkpointu `final.pt`.

```powershell
python experiments/cnn_segmentation/evaluate_segmentation.py --split val     # opcjonalnie: ocena samej segmentacji
python experiments/cnn_segmentation/build_chars.py                           # wycinki znaków (słaba etykietyzacja)
python experiments/cnn_segmentation/train.py --name round0
python experiments/cnn_segmentation/align_chars.py --checkpoint experiments/checkpoints/cnn/round0.pt
python experiments/cnn_segmentation/train.py --name round1 --data chars_aligned
python experiments/cnn_segmentation/align_chars.py --checkpoint experiments/checkpoints/cnn/round1.pt
python experiments/cnn_segmentation/train.py --name final --data chars_aligned
python experiments/cnn_segmentation/evaluate.py --split val --tune           # strojenie wag rerank (tylko val!)
python experiments/cnn_segmentation/evaluate.py --split test
python experiments/cnn_segmentation/predict.py dataset/0310CRG.png --show
```
- Po `--tune` najlepsze wagi trzeba wpisać ręcznie jako `DEFAULT_ALPHA / DEFAULT_BETA / DEFAULT_GAMMA` w `predict.py` (obecne: 30 / 2 / 0,5 - dobrane dla obecnego `final.pt`). Każdy ponowny trening `final` wymaga ponownego strojenia.
- Wyniki: `experiments/results/cnn/final/` (`summary_<split>.json`, `pipeline_<split>.csv`, `errors_<split>.png`, `confusion_<split>.png`, `tune_rerank_val.csv`).
- Ablacje (~1 h na CPU): `python experiments/cnn_segmentation/ablations.py` -> `experiments/results/cnn/ablations.csv`. Istniejący `final.pt` jest w nich tylko oceniany, nigdy nadpisywany.

### Model odniesienia - fast-plate-ocr bez uczenia, katalog `experiments/pretrained_ocr/`

Gotowy OCR tablic rejestracyjnych [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) z modelami wytrenowanymi przez autora biblioteki na dużych zbiorach tablic z wielu krajów, użyty bez żadnego uczenia na naszych danych. Model dostaje cały obraz tablicy i od razu zwraca tekst (stała liczba pozycji ze znakiem wypełnienia, bez segmentacji); modele "global" rozpoznają też kraj. Wejście przygotowuje sama biblioteka według konfiguracji modelu, wynik jest tylko ograniczany do alfabetu etykiet. Porównywane są cztery modele (`cct-s-v2-global-model` - domyślny zalecany przez autora, `cct-xs-v2-global-model`, `global-plates-mobile-vit-v2-model`, `european-plates-mobile-vit-v2-model`); model wybieramy na val.

```powershell
python -m pip install "fast-plate-ocr[onnx]"                                                    # jednorazowo; wagi ~5 MB/model pobierane przy 1. użyciu
python experiments/pretrained_ocr/fast_plate_ocr_eval.py --split val                                  # wszystkie modele - wybór na val
python experiments/pretrained_ocr/fast_plate_ocr_eval.py --split test --model cct-xs-v2-global-model  # test tylko dla wybranego modelu
```
Model wybrany na val: `cct-xs-v2-global-model` (91,5% tablic; pozostałe: `cct-s-v2` 88,7%, `global-plates-mobile-vit-v2` 87,7%, `european-plates-mobile-vit-v2` 84,0%).
Wyniki (te same metryki co dla pozostałych modeli): `experiments/results/pretrained_ocr/fast_plate_ocr_<model>/` - `summary_<split>.json`, `predictions_<split>.csv` (z rozpoznanym krajem), `errors_<split>.png`.

**Ograniczenie:** używany zbiór danych (European License Plates, Kaggle) jest publiczny, a autor fast-plate-ocr nie publikuje listy obrazów użytych do uczenia modeli. Nie można więc wykluczyć, że część naszych obrazów walidacyjnych i testowych (lub inne zdjęcia tych samych tablic) była w zbiorze uczącym tych modeli. Nie da się tego sprawdzić, dlatego wynik fast-plate-ocr należy traktować jako optymistyczne oszacowanie z góry, a nie wynik na danych, których model nie widział. Nasze modele (CNN + segmentacja, CRNN) były uczone wyłącznie na podziale train i ich wyniki na test tego problemu nie mają. Porównanie pokazuje zatem, jak daleko są nasze modele od dojrzałego, gotowego rozwiązania uczonego na dużo większych danych, a nie który model jest "lepszy" w ścisłym sensie.

### Model 2 - CRNN (CNN + BiLSTM + CTC), katalog `experiments/crnn/`

Cała tablica (skala szarości) skalowana do stałego rozmiaru - w modelu końcowym 48x192 z marginesem 4% po bokach (konfiguracja domyślna `train.py`: 32x128). Warstwy konwolucyjne zmniejszają wysokość do 1, a kolumny obrazu (szerokość / 4, czyli 48 kroków) tworzą sekwencję dla dwukierunkowego LSTM. Uczenie funkcją CTC wyłącznie na tekście całej tablicy - bez etykiet pojedynczych znaków i bez segmentacji. Ze względu na mały zbiór (516 obrazów treningowych) stosowana jest augmentacja: perspektywa, przekształcenia afiniczne, rozmycie, jasność/kontrast, szum, erozja/dylatacja, odwrócenie jasności. Odczyt: dekodowanie greedy CTC. Ewaluacja metrykami z etapu 0 (`common/metrics.py`) na tym samym podziale co model CNN.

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
- `experiments/checkpoints/crnn/default.pt` - najlepsza epoka tego treningu (poza gitem),
- `experiments/results/crnn/default/history.csv`, `training_curves.png` - przebieg treningu.

To konfiguracja domyślna 32x128 (nazwa `default`). Model końcowy (48x192) - patrz "Model końcowy CRNN" niżej.

Przez pierwsze ~30-40 epok strata stoi w miejscu, a dokładność wynosi 0 (typowy "płaskowyż" CTC, sieć przewiduje same puste symbole) - to normalne, early stopping nie działa przed epoką `--min-epochs` (60). Dokładność "train" w logu liczona jest z augmentacją i dropoutem, więc jest zaniżona; dokładność na czystych obrazach treningowych daje `evaluate.py --split train`.

Każdy parametr konfiguracji można zmienić z linii poleceń (`--nazwa-parametru`, dla wartości logicznych `--no-...`), np.:

```powershell
python experiments/crnn/train.py --name test_w160 --img-width 160 --pad 0.04
python experiments/crnn/train.py --name test_no_aug --no-augment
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

**4. Ablacje** (~3 h na CPU)

```powershell
python experiments/crnn/ablations.py
python experiments/crnn/ablations.py --only base no_aug     # wybrane warianty
python experiments/crnn/ablations.py --skip-existing        # bez ponownego treningu (tylko ocena)
```
Każdy wariant to konfiguracja domyślna (32x128) z jedną zmianą; wariant bazowy nazywa się `base`. Warianty rozmiaru wejścia (`base_e250`, `w160_e250`, `w192_e250`, `h48w192_e250`) mają limit 250 epok, bo większe wejście później wychodzi z płaskowyżu CTC. `h48w192_e250` to model końcowy - jest tylko oceniany, nigdy trenowany ponownie ani nadpisywany. Dla każdego liczone są metryki na val i dokładność na czystym zbiorze train. Wynik: `experiments/results/crnn/ablations.csv`. Warianty `base_seed1` / `base_seed2` pokazują rozrzut wyników przy samej zmianie ziarna - mniejsze różnice między wariantami nie są istotne (przy 106 tablicach val jedna tablica to ~0,9 p.p.).

**5. Odczyt pojedynczego obrazu**

```powershell
python experiments/crnn/predict.py dataset/0310CRG.png
```

**Uwaga metodyczna:** konfigurację (rozmiar wejścia, warianty z ablacji) wybieramy na podstawie wyników na **val**. Zbiór **test** uruchamiamy tylko dla wybranego modelu - wybór na teście zawyżyłby wynik.

**Model końcowy CRNN:** `experiments/checkpoints/crnn/h48w192_e250.pt` - wejście 48x192, margines 4%, 250 epok. Wybrany na val (najwyższa dokładność tablic, przy remisie niższy CER, potem wyższa średnia z 10 ostatnich epok). Jest domyślnym modelem w `predict.py` i `evaluate.py` (bez `--checkpoint`). Odtworzenie:

```powershell
python experiments/crnn/train.py --name h48w192_e250 --img-height 48 --img-width 192 --pad 0.04 --epochs 250
```

### Ostateczne porównanie modeli - `experiments/final_comparison.py`

Uruchamia trzy modele końcowe - każdy osobno, na tych samych obrazach testowych, z tymi samymi metrykami (`common/metrics.py`). Każdy z nich został wybrany wcześniej wyłącznie na val:

| Model | Checkpoint / wariant |
|---|---|
| CNN + segmentacja | `experiments/checkpoints/cnn/final.pt`, tryb `rerank` z wagami dobranymi na val |
| CRNN | `experiments/checkpoints/crnn/h48w192_e250.pt` (domyślny w `crnn/predict.py`) |
| fast-plate-ocr (bez uczenia) | `cct-xs-v2-global-model` (najlepszy z 4 modeli na val) |

**Wymagania:** wytrenowane checkpointy obu modeli (`cnn/final.pt` z kroków CNN, `crnn/h48w192_e250.pt`) oraz zainstalowany `fast-plate-ocr[onnx]`.

```powershell
python experiments/final_comparison.py                # zbiór testowy (~30 s na CPU)
python experiments/final_comparison.py --split val    # kontrolnie na walidacji
```

Wynik w konsoli i w `experiments/results/final_comparison/`:
- `comparison_<split>.csv` - dokładność tablic z 95% przedziałem ufności (Wilson), CER, dokładność długości, dokładność osobno dla tablic jedno- i dwurzędowych, czas odczytu tablicy na CPU, liczba parametrów,
- `mcnemar_<split>.csv` - dokładny test McNemara dla każdej pary modeli (na ilu tablicach tylko jeden z modeli ma rację i czy różnica jest istotna przy p < 0,05),
- `predictions_<split>.csv` - odczyt każdej tablicy przez każdy model, w kolumnach obok siebie,
- `summary_<split>.json` - całość + najczęstsze pomyłki znaków każdego modelu.

Przy ~110 tablicach testowych przedział ufności dokładności ma szerokość ok. +-7-8 p.p., dlatego o tym, czy jeden model jest lepszy od drugiego, rozstrzyga test McNemara, a nie sama różnica procentów. Wynik fast-plate-ocr obarczony jest ograniczeniem opisanym wyżej (publiczny zbiór danych).
