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

### Dwa zbiory danych

| Zbiór | Zawartość |
|---|---|
| `dataset_old` | oryginalne etykiety z Kaggle |
| `dataset` | poprawione etykiety (literówki, etykiety innych tablic). Większość pomyłek O/0 i I/1 zostawiono świadomie |

Każdy skrypt przyjmuje opcję `--dataset dataset` albo `--dataset dataset_old` (domyślnie `dataset`). Każdy zbiór ma osobne katalogi: `experiments/splits/<zbiór>/`, `experiments/data/<zbiór>/`, `experiments/checkpoints/<zbiór>/`, `experiments/results/<zbiór>/`.

Podział `dataset` jest **przeniesiony** z `dataset_old`: to samo zdjęcie trafia do tego samego zbioru. Dzięki temu różnica wyników pochodzi z poprawy etykiet, a nie z innego losowania.

### Eksperymenty i ablacje

**Eksperyment** to każde kontrolowane porównanie. **Ablacja** jest jego szczególnym rodzajem: usuwamy lub ograniczamy jeden element modelu, żeby zmierzyć jego wkład. Zmiana rozmiaru wejścia albo dołożenie warstwy to eksperyment, ale nie ablacja. W skryptach odpowiadają temu grupy `ablation` i `experiment`.

- Każdy wariant różni się jedną zmianą od wariantu odniesienia i jest uczony na 3 ziarnach: 10, 100, 1000. Kolejność: wszystkie warianty na jednym ziarnie, potem następne ziarno.
- Domyślnie uruchamiany jest **zestaw podstawowy** (w tabelach oznaczony gwiazdką), czyli CNN: `base`, `weak_labels`, `no_aug`, `no_noise`, oraz CRNN: `base`, `no_aug`, `no_lstm`, `h48w192`. To 12 przebiegów na model i zbiór. Pozostałe warianty są opcjonalne: `--group all` albo `--only <wariant>`.
- Wynik to średnia ± odchylenie standardowe (n-1). Różnica względem odniesienia liczona jest parami, na tych samych ziarnach (sparowany test t). Przy 3 ziarnach wartość p jest wskazówką, a nie dowodem.
- `plate_acc_o0i1` to metryka pomocnicza, w której O = 0 oraz I = 1.
- Przerwane obliczenia wznawia ta sama komenda. Przebiegi ukończone z tą samą konfiguracją i tym samym podziałem są pomijane (`--force` uczy od nowa).

**CNN z segmentacją** (`experiments/cnn_segmentation/ablations.py`). Dla każdego ziarna powtarzany jest cały proces razem z uzgadnianiem etykiet znaków, a wagi rerank są strojone na val osobno dla każdego przebiegu.

| Grupa | Wariant | Zmiana względem `base` |
|---|---|---|
| ablacja | `weak_labels`* | bez uzgadniania etykiet znaków |
| ablacja | `no_aug`* | bez augmentacji |
| ablacja | `no_noise`* | bez klasy `noise` |
| ablacja | `balance_none` | bez ważenia klas |
| ablacja | `no_dropout` | bez dropoutu |
| ablacja | `no_smoothing` | bez label smoothing |
| eksperyment | `balance_sampler` | losowanie ważone zamiast wag klas |
| eksperyment | `blocks2` | 2 bloki konwolucyjne zamiast 3 |
| eksperyment | `convs1` | 1 konwolucja w bloku zamiast 2 (3 warstwy konwolucyjne zamiast 6) |
| eksperyment | `blocks2_convs1` | 2 bloki po 1 konwolucji (2 warstwy konwolucyjne); odniesieniem jest `convs1` |
| eksperyment | `width16` | węższa sieć |

Kolumny `heuristic` i `rerank` pokazują dodatkowo, ile daje wybór wariantu segmentacji przez sieć.

**CRNN** (`experiments/crnn/ablations.py`). Wszystkie warianty przechodzą pełny harmonogram uczenia (250 epok, bez early stoppingu), zapisywana jest najlepsza epoka na val.

| Grupa | Wariant | Zmiana |
|---|---|---|
| ablacja | `no_aug`* | bez augmentacji |
| ablacja | `aug_geo` / `aug_photo` | tylko augmentacja geometryczna / tylko wyglądu |
| ablacja | `no_lstm`* | bez BiLSTM |
| ablacja | `no_dropout` | bez dropoutu |
| ablacja | `conv3` / `conv2` | 3 / 2 bloki konwolucyjne zamiast 4 |
| eksperyment | `lstm2` | 2 warstwy BiLSTM |
| eksperyment | `lstm_h64` / `lstm_h256` | BiLSTM z 64 / 256 jednostkami zamiast 128 |
| eksperyment | `width16` / `width64` | węższa / szersza sieć (16 / 64 kanały w pierwszym bloku zamiast 32) |
| eksperyment | `data50` | połowa tablic treningowych, tyle samo kroków uczenia |
| eksperyment | `pad` | margines 4% po bokach |
| eksperyment | `h48w192`* | wejście 48x192 z marginesem 4%; odniesieniem jest `base` |
| eksperyment | `w160`, `w192` | wejście 32x160, 32x192 z marginesem; odniesieniem jest `pad` |

**Reguła wyboru modeli końcowych** (ustalona przed uruchomieniem, wyłącznie na val zbioru `dataset`; te same warianty dla obu zbiorów):
- CNN: `base`.
- CRNN: `base` albo `h48w192`, ten o wyższej średniej dokładności tablic. Gdy różnica jest mniejsza niż 1 p.p., decyduje niższy średni CER.
- fast-plate-ocr: najwyższa dokładność tablic, przy remisie niższy CER.

Zbiór testowy uruchamiamy dopiero po wyborze, dla wszystkich 3 ziaren wybranego wariantu.

### Uruchomienie wszystkich eksperymentów (serwer Linux)

Zbiorów danych nie ma w repozytorium - katalogi `dataset/` i `dataset_old/` trzeba skopiować do katalogu głównego. Wszystkie komendy uruchamiamy z katalogu głównego. W Windows działają te same komendy `python ...`.

**1. Środowisko**

```bash
git clone https://github.com/szybec31/License_plates.git
cd License_plates
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
# serwer bez ekranu: zostaje tylko opencv bez okien
python -m pip uninstall -y opencv-python opencv-python-headless
python -m pip install opencv-python-headless
python -c "import torch; print(torch.__version__, 'GPU:', torch.cuda.is_available())"
```

**2. Dane i podział** (najpierw `dataset_old`)

```bash
python experiments/check_duplicates.py --dataset dataset_old
python experiments/check_duplicates.py --dataset dataset
python experiments/make_split.py --dataset dataset_old    # 516 / 106 / 112
python experiments/make_split.py --dataset dataset        # 518 / 103 / 112
python experiments/audit_dataset.py --dataset dataset_old
python experiments/audit_dataset.py --dataset dataset
```

**3. Próba działania** (2 epoki, 1 ziarno, osobne pliki `smoke_*`)

```bash
python experiments/cnn_segmentation/ablations.py --dataset dataset --smoke
python experiments/crnn/ablations.py --dataset dataset --smoke
```

**Liczba wątków.** Na serwerach z wieloma rdzeniami PyTorch i OpenCV potrafią uruchomić tyle wątków, że zamiast przyspieszać, blokują się nawzajem. Szczególnie dotyczy to sytuacji, gdy zadanie ma przydzielone tylko kilka rdzeni. Przed długimi obliczeniami:

```bash
nproc                                   # rdzenie dostępne dla zadania
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4   # nie więcej niż nproc
```

**4. Eksperymenty CNN**

```bash
for d in dataset_old dataset; do
  python experiments/cnn_segmentation/evaluate_segmentation.py --dataset $d --split val
  python experiments/cnn_segmentation/build_chars.py --dataset $d
  python experiments/cnn_segmentation/ablations.py --dataset $d
done
```

**5. Eksperymenty CRNN**

```bash
for d in dataset_old dataset; do
  python experiments/crnn/ablations.py --dataset $d
done
```

**6. Model odniesienia na val**

```bash
for d in dataset_old dataset; do
  python experiments/pretrained_ocr/fast_plate_ocr_eval.py --dataset $d --split val
done
```

**7. Wybór modeli na val** według reguły wyżej (`experiments/results/dataset/{cnn,crnn}/ablations.csv`).

**8. Test** - raz, dla wybranych wariantów (podaj własny wybór, jeśli jest inny)

```bash
for d in dataset_old dataset; do
  python experiments/final_comparison.py --dataset $d --cnn-variant base --crnn-variant h48w192 --ocr-model cct-xs-v2-global-model
done
```

**9. Porównanie zbiorów**

```bash
python experiments/compare_datasets.py
```

Przydatne opcje obu skryptów `ablations.py`:

| Opcja | Działanie |
|---|---|
| `--only base no_aug` | tylko wybrane warianty, każdy na 3 ziarnach |
| `--group all` | wszystkie warianty zamiast zestawu podstawowego |
| `--group ablation` / `--group experiment` | wszystkie ablacje / wszystkie pozostałe eksperymenty (oraz `base`) |
| `--seeds 10 100` | wybrane ziarna |
| `--summary` | tylko przeliczenie tabel z gotowych wyników |
| `--force` | ponowny trening ukończonych przebiegów |
| `--device cpu` / `--device gpu` | trening na procesorze / na karcie NVIDIA (domyślnie `auto`: GPU, jeżeli jest dostępne) |

### CPU czy GPU

Urządzenie treningu wybiera opcja `--device auto | cpu | gpu`, dostępna też w `train.py` i `predict.py`. Ustawienie domyślne zmienia się w jednym miejscu: `DEFAULT_DEVICE` w `experiments/common/device.py`. Ocena całych tablic po treningu zawsze działa na CPU.

GPU wymaga PyTorcha z CUDA (zwykłe `pip install torch` w Windows instaluje wersję tylko na CPU):

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cu132 "torch==2.15.0+cu132" "torchvision==0.29.1+cu132"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Ta sama wersja działa też z `--device cpu`. To samo ziarno daje na CPU i GPU nieco inne wyniki, a urządzenie nie wpływa na pomijanie ukończonych przebiegów, więc porównywane warianty najlepiej liczyć na jednym urządzeniu. Użyte urządzenie zapisuje `result.json`.

### Wyniki

| Plik w `experiments/results/` | Zawartość |
|---|---|
| `<zbiór>/{cnn,crnn}/ablations.csv` | średnia i odchylenie każdego wariantu, różnica względem odniesienia |
| `<zbiór>/{cnn,crnn}/ablations_runs.csv` | każdy przebieg osobno |
| `<zbiór>/{cnn,crnn}/<wariant>_seed<k>/` | historia i krzywe uczenia, `result.json` |
| `<zbiór>/pretrained_ocr/` | modele fast-plate-ocr |
| `<zbiór>/final_comparison/` | test: średnie, przedziały ufności, różnice między modelami, odczyty |
| `dataset_comparison/` | `dataset_old` i `dataset` obok siebie |

W porównaniu zbiorów na teście `old_fixed` oznacza model uczony na starych etykietach, ale oceniany na poprawionych. Różnica `new - old_fixed` to wpływ czystszych danych uczących.

### Modele

**Model 1 - CNN z segmentacją** (`experiments/cnn_segmentation/`). Segmentacja tablicy na znaki metodami OpenCV (`segment.py`, 16 wariantów binaryzacji), potem klasyfikacja wycinków 32x32 małą siecią konwolucyjną (36 znaków i klasa `noise`). Tryb `rerank` wybiera wariant segmentacji z pomocą sieci; wagi ALPHA / BETA / GAMMA dobrane na val są zapisane w checkpoincie.

**Model 2 - CRNN** (`experiments/crnn/`). Cała tablica w skali szarości skalowana do stałego rozmiaru, warstwy konwolucyjne, BiLSTM po osi szerokości, uczenie funkcją CTC na tekście całej tablicy, dekodowanie greedy. Przez pierwsze kilkadziesiąt epok dokładność wynosi 0 (płaskowyż CTC) - to normalne.

**Model odniesienia - fast-plate-ocr** (`experiments/pretrained_ocr/`). Gotowy OCR tablic [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), użyty bez uczenia na naszych danych. Nie ma ziaren ani odchylenia, bo jest deterministyczny.

**Ograniczenie:** używany zbiór danych (European License Plates, Kaggle) jest publiczny, a autor fast-plate-ocr nie publikuje listy obrazów użytych do uczenia modeli. Nie można więc wykluczyć, że część naszych obrazów walidacyjnych i testowych (lub inne zdjęcia tych samych tablic) była w zbiorze uczącym tych modeli. Nie da się tego sprawdzić, dlatego wynik fast-plate-ocr należy traktować jako optymistyczne oszacowanie z góry, a nie wynik na danych, których model nie widział. Nasze modele (CNN + segmentacja, CRNN) były uczone wyłącznie na podziale train i ich wyniki na test tego problemu nie mają. Porównanie pokazuje zatem, jak daleko są nasze modele od dojrzałego, gotowego rozwiązania uczonego na dużo większych danych, a nie który model jest "lepszy" w ścisłym sensie.

**Odczyt pojedynczego obrazu** (po wytrenowaniu, domyślnie ziarno 10)

```bash
python experiments/cnn_segmentation/predict.py --dataset dataset dataset/0310CRG.png
python experiments/crnn/predict.py --dataset dataset dataset/0310CRG.png
```
