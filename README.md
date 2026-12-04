# Projekt 2: analiza danych Citi Bike w Apache Spark

Aplikacja w PySpark (Spark DataFrame + `pyspark.ml`) dla przejazdów Citi Bike z czterech miesięcy 2024
(**czerwiec-wrzesień**). Rozwiązuje dwa problemy:

1. **klasyfikacja** - czy przejazd wykonał klient okazjonalny (`casual`) czy abonent (`member`):
   regresja logistyczna vs las losowy,
2. **grupowanie** - podział stacji według charakteru ruchu: KMeans vs BisectingKMeans.

Sprawozdanie: `docs/sprawozdanie.md`.

## Źródło danych
- strona: https://citibikenyc.com/system-data
- archiwa: `https://s3.amazonaws.com/tripdata/2024MM-citibike-tripdata.zip`
- miesiące w `config.json`: `202406`, `202407`, `202408`, `202409`

Danych nie trzeba pobierać ręcznie - robi to skrypt `scripts/01_download_data.py`.

## Struktura
```text
config.json            # ziarno, miesiące, reguły czyszczenia, siatki parametrów, podział danych
spark_app/common.py    # sesja Spark, ścieżki, zapis wyników
scripts/
  01_download_data.py  # pobranie i rozpakowanie archiwów
  02_prepare_data.py   # wczytanie do Spark, raport jakości, czyszczenie, cechy -> parquet
  03_statistics.py     # statystyki, rozkłady, korelacje, test chi-kwadrat
  04_classification.py # problem 1: LR vs RF, walidacja krzyżowa, zbiór testowy
  05_clustering.py     # problem 2: KMeans vs BisectingKMeans, wybór k
  06_load_models.py    # ponowne wczytanie zapisanych modeli i sprawdzenie wyników
outputs/               # tabele CSV/JSON i wykresy PNG
models/                # zapisane modele (PipelineModel)
docs/sprawozdanie.md   # sprawozdanie
```

## Wymagane wersje
- Python 3.11 / 3.12
- Java 17 (w Colab: `openjdk-17-jre-headless`)
- biblioteki z `requirements.txt` (`pyspark==3.5.5`, pandas, matplotlib)

## Uruchomienie w Google Colab (zalecane)
1. Umieść katalog projektu w sesji Colab (upload, rozpakowanie archiwum, Drive - dowolnie), tak aby w katalogu roboczym były `scripts/`, `config.json` i `requirements.txt`. Folderu `data/` nie trzeba wgrywać - pobierze go skrypt `01`.
2. W notatniku:

```python
%cd /sciezka/do/katalogu/projektu   # katalog z config.json i scripts/

!apt-get install -y -qq openjdk-17-jre-headless > /dev/null
!pip install -q -r requirements.txt

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
os.environ["DATA_DIR"] = "/content/data"   # surowe i czyste dane poza katalogiem projektu
```

```python
!python scripts/01_download_data.py
!python scripts/02_prepare_data.py
!python scripts/03_statistics.py
!python scripts/04_classification.py
!python scripts/05_clustering.py
!python scripts/06_load_models.py
```

`outputs/` i `models/` trafiają do katalogu projektu.  
`DATA_DIR` (`/content/data`) znika po końcu sesji Colab - wtedy trzeba ponownie odpalić `01` i `02`.  
Jeśli katalog projektu też jest tylko w `/content` (bez trwałego zapisu), przed rozłączeniem pobierz `outputs/` i `models/`.


## Uruchomienie lokalnie (opcjonalnie)
Python 3.11/3.12, Java 17, `pip install -r requirements.txt`, potem te same skrypty `01`-`06` z katalogu projektu.  

## Powtarzalność
- parametry w `config.json` (ziarno `42`, frakcja próby, train/test, foldy, siatki),
- każdy krok zapisuje `outputs/run_info/` (konfiguracja, wersja Spark/Python),
- metryki i podział: `outputs/classification/metrics.json`, `outputs/clustering/metrics.json`,
- modele w `models/`; `06_load_models.py` sprawdza, że po wczytaniu dają te same wyniki.
