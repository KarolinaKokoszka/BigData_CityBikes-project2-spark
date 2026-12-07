# Big Data - sprawozdanie z projektu 2: Analiza danych Citi Bike w Apache Spark

*Aleksandra Frączek, Karolina Kokoszka* 

**Temat:** Typ klienta i charakter stacji w systemie Citi Bike (Nowy Jork)  
**Technologie:** Python, Apache Spark 3.5 (DataFrame, `pyspark.ml`), Google Colab  
**Dane:** przejazdy Citi Bike, czerwiec-wrzesień 2024, ok. 19 mln rekordów


## 1. Problemy i cel

System Citi Bike ma dwóch typów klientów: abonentów (`member`) i klientów okazjonalnych (`casual`). Operatorowi może być potrzebna wiedza dotycząca tego kto i gdzie jeździ, żeby planować rowery, ładowanie e-bike i kampanie abonamentowe.

| | Problem 1 | Problem 2 |
|---|---|---|
| Typ | klasyfikacja | grupowanie |
| Cel | czy przejazd zrobił `casual` czy `member` | podział stacji według charakteru ruchu |
| Jednostka | przejazd | stacja startowa |
| Algorytmy | regresja logistyczna, las losowy | KMeans, BisectingKMeans |
| Ocena | AUC-ROC, AUC-PR, F1, precyzja/czułość `casual` | silhouette, WSSSE, profile klastrów |

To różne cele, różne dane wejściowe i osobna ocena.



## 2. Źródło i dane

**Źródło:** [Citi Bike System Data](https://citibikenyc.com/system-data), archiwa:
`https://s3.amazonaws.com/tripdata/2024MM-citibike-tripdata.zip`.
**Zakres danych:** czerwiec-wrzesień 2024 (sezon letni / wczesna jesień). To te same dane publiczne Citi Bike co w projekcie 1. Wybrano **4 z 5 najbardziej aktywnych miesiący** roku (obejmujące pełny sezon letni), żeby mieć dużo przejazdów i wyraźny udział klientów okazjonalnych, a jednocześnie zmieścić się w zasobach środowiska pracy.    
**Rozmiar: 19 107 945** wierszy wejściowych.

| Pole | Opis |
|---|---|
| `ride_id` | id przejazdu |
| `rideable_type` | `classic_bike` / `electric_bike` |
| `started_at`, `ended_at` | czasy |
| stacje i współrzędne | start/koniec |
| `member_casual` | typ klienta |



## 3. Architektura projektu

```text
01_download_data.py   pobranie ZIP/CSV
02_prepare_data.py    Spark DF -> czyszczenie -> cechy -> parquet
03_statistics.py      statystyki, rozkłady, korelacje
04_classification.py  LR vs RF (CV + zbiór testowy)
05_clustering.py      KMeans vs BisectingKMeans
06_load_models.py     ponowne wczytanie modeli
```

Wyniki (tabele CSV/JSON, metryki) oraz wykresy PNG są zapisywane w `outputs/`, a wytrenowane modele w `models/`.  
Parametry: `config.json`. Uruchomienie: `README.md`.



## 4. Czyszczenie danych

Pliki CSV są wczytywane do Spark DataFrame z jawnym schematem (typy kolumn ustalone z góry). Daty są zmieniane funkcją `to_timestamp`: poprawny zapis staje się czasem, a zły format daje `null` i jest potem usuwany razem z innymi brakami.

### Braki przed czyszczeniem

Najwięcej braków dotyczy końca przejazdu (rower oddany poza stacją albo zgubiony sygnał GPS). Pola kluczowe (`ride_id`, daty, typ roweru, `member_casual`) są kompletne.

| Kolumna | Braki |
|---|---:|
| start stacji / start lat-lng | 11 817 |
| end_station_name | 51 416 |
| end lat/lng | 54 971 |
| `ride_id`, daty, typ roweru, `member_casual` | 0 |

### Kroki czyszczenia

| Krok | Zostało | Usunięto |
|---|---:|---:|
| dane wejściowe | 19 107 945 | - |
| braki w kluczowych polach | 19 045 733 | 62 212 |
| duplikaty `ride_id` | 19 045 733 | 0 |
| start poza VI-IX | 19 044 531 | 1 202 |
| złe kategorie | 19 044 531 | 0 |
| czas poza 1-180 min | 19 022 699 | 21 832 |
| współrzędne poza NYC | **19 022 584** | 115 |

Łącznie odrzucono **0,45%** wierszy. 
Uzasadnienie: 
- bez współrzędnych końca nie da się policzyć dystansu, 
- czas poniżej 1 minuty to zwykle fałszywy start, a powyżej 3 godzin - typowo rower nieoddany poprawnie, co zawyża średnie
- współrzędne poza obszarem Nowego Jorku to błędny GPS.
Jeśli brakuje tylko nazwy stacji, uzupełniana jest wartością `unknown` - przejazd zostaje w zbiorze, ale nie jest używany przy grupowaniu stacji.

Czyste dane zapisywane są do `data/clean/trips.parquet`, a szczegółowy raport do `outputs/quality/`.

Wyniki z konsoli z krokami czyszczenia:
![alt text](image.png)



## 5. Analiza statystyczna

### Podstawowe statystyki

| Typ | Przejazdy | Śr. czas | Mediana | Śr. dystans | E-bike | Weekend | Powroty |
|---|---:|---:|---:|---:|---:|---:|---:|
| casual | 4 267 045 (22,4%) | 18,81 min | 13,61 | 2,28 km | 70,8% | 36,4% | 4,9% |
| member | 14 755 539 (77,6%) | 11,76 min | 8,79 | 2,06 km | 64,4% | 24,9% | 1,8% |

Kwantyle (wszyscy): mediana czasu **9,7 min**, 99. percentyl ≈ 62 min; mediana dystansu **1,6 km**, 99. percentyl ≈ 8,6 km. Rozkłady prawostronnie skośne.

### Rozkłady

| Miesiąc | Przejazdy | Udział casual |
|---|---:|---:|
| czerwiec | 4 761 705 | 23,2% |
| lipiec | 4 701 858 | 22,9% |
| sierpień | 4 582 762 | 23,0% |
| wrzesień | 4 976 259 | 20,7% |

Poniższe wykresy pokazują, czym różnią się obie grupy:
- **miesiące** - w VI-IX ruch jest duży, udział `casual` jest wysoki i dość stabilny, we wrześniu rośnie udział abonentów,
- **godziny** - `member` ma dwa szczyty (rano i po południu/wieczorem), `casual` jeden, rozciągnięty na popołudnie,
- **dni tygodnia** - trochę większy udział abonamentów jest w tygodniu, natomiast użytkownicy casual jeżdżą częściej w weekend,
- **czas przejazdu** - rozkład `casual` jest przesunięty w stronę dłuższych wyjazdów.

<table>
<tr>
<td width="50%">

<img src="../outputs/statistics/figures/rides_by_month.png" alt="Przejazdy w miesiącach" />

<p><em>Liczba przejazdów w miesiącach VI-IX według typu klienta</em></p>

</td>
<td width="50%">

<img src="../outputs/statistics/figures/rides_by_hour.png" alt="Rozkład godzin startu" />

<p><em>Rozkład godzin startu (udział w grupie)</em></p>

</td>
</tr>
<tr>
<td width="50%">

<img src="../outputs/statistics/figures/rides_by_day.png" alt="Przejazdy w dniach tygodnia" />

<p><em>Przejazdy w dniach tygodnia</em></p>

</td>
<td width="50%">

<img src="../outputs/statistics/figures/duration_histogram.png" alt="Rozkład czasu przejazdu" />

<p><em>Rozkład czasu przejazdu (koszyki 5 min)</em></p>

</td>
</tr>
</table>

### Korelacje

Korelacja mówi, czy dwie cechy liczbowe zmieniają się razem. Wartość blisko 0 = brak związku, blisko +/-1 = silny związek (dodatni lub ujemny). **Pearson** łapie zależność liniową, **Spearman** - monotoniczną (także nieliniową). Pearson liczymy na całym zbiorze, Spearmana na 2% próbie (wymaga sortowania).

| Para | Pearson | Spearman |
|---|---:|---:|
| czas - dystans | 0,56 | 0,74 |
| czas - `is_casual` | 0,23 | 0,22 |
| dystans - powrót | -0,18 | -0,27 |
| weekend - `is_casual` | 0,11 | 0,11 |

Najsilniejsza para to czas-dystans. Spearman jest wyższy niż Pearson, więc zależność jest monotoniczna, ale nie całkiem liniowa (dłuższe przejazdy częściej z postojami). Związek czasu z `casual` jest umiarkowany - to już zapowiada, że klasyfikacja nie będzie trywialna.

<img src="../outputs/statistics/figures/correlation_pearson.png" alt="Korelacja Pearsona" width="420" />

<p><em>Macierz korelacji Pearsona</em></p>

### Chi-kwadrat + V Craméra

Dla cech kategorycznych (np. dzień tygodnia, godzina, typ roweru) korelacja Pearsona nie pasuje. **Test chi-kwadrat** sprawdza, czy typ klienta zależy od danej cechy. Przy ~19 mln wierszy p-value wychodzi ≈ 0 prawie zawsze, więc sam wynik „istotny” mało mówi. Dlatego sprawdzono też **V Craméra** (0 = brak zależności, 1 = pełna): mierzy *siłę* związku.

| Cecha | V Craméra |
|---|---:|
| dzień tygodnia | 0,112 |
| weekend | 0,107 |
| godzina | 0,107 |
| typ roweru | 0,056 |
| miesiąc | 0,024 |

Zależności są słabe, najmocniejsze dotyczą cech kalendarzowych: dnia tygodnia, weekendu i godziny. To uzasadnia te cechy w klasyfikacji.



## 6. Problem 1 - klasyfikacja typu klienta

Celem jest rozpoznanie, czy dany przejazd wykonał klient okazjonalny (`casual`), czy abonent (`member`). To uczenie nadzorowane: znamy etykietę i porównujemy dwa algorytmy z `pyspark.ml`.

### Przygotowanie danych

Etykieta: `casual = 1`, `member = 0` (klasa pozytywna to mniejsza, ciekawsza biznesowo grupa).

Na pełnym zbiorze (~19 mln) walidacja krzyżowa lasu losowego byłaby bardzo kosztowna czasowo (obliczenia uruchamiano w Colab), a zysk jakościowy niewielki. Dlatego użyto **3% próby** z ziarnem 42 (ok. 570 tys. przejazdów) i podzielono ją 80/20 na zbiór treningowy (456 475) oraz testowy (113 642). Podział następuje **przed** jakimkolwiek dopasowaniem modelu.

Indexer, scaler i wagi klas są liczone wyłącznie na treningu, żeby informacja z testu nie przeciekała do uczenia. Ponieważ `casual` to ok. 22% danych, stosowane są wagi klas (casual ≈ 2,23, member ≈ 0,64), bez tego model mógłby prawie zawsze typować `member` i mieć wysoką trafność przy zerowym wykrywaniu klientów okazjonalnych.

### Dobór i przekształcanie cech

| Cecha | Przekształcenie | Uzasadnienie |
|---|---|---|
| czas, dystans | `log1p` | rozkłady silnie skośne |
| prędkość | dystans / czas | casual zwykle jedzie wolniej (z postojami) |
| godzina | sin / cos | cecha cykliczna (23:00 blisko 0:00) |
| powrót, współrzędne | bez zmian | rekreacja i lokalizacja różnicują klientów |
| typ roweru, dzień, miesiąc | indexer (+ One-Hot Encoding dla LR) | zmienne kategoryczne |

Odrzucamy `ride_id` (bez treści), surowe daty (zastąpione godziną, dniem i miesiącem) oraz nazwy stacji (tysiące kategorii - ryzyko przeuczenia, miejsce niosą współrzędne).

Pipeline różni się w zależności od algorytmu:
- **regresja logistyczna** - One-Hot Encoding kategorii i `StandardScaler` (model liniowy wymaga porównywalnych skal),
- **las losowy** - same indeksy, bez One-Hot Encoding i skalowania (drzewa dzielą dane progami).

### Dobór parametrów

Parametry dobieramy przez `CrossValidator` (3 foldy) na zbiorze treningowym. Kryterium wyboru: AUC-ROC.

| Model | Parametry | AUC (CV) |
|---|---|---:|
| LR | regParam=0,0 | **0,7031** |
| LR | regParam=0,01 | 0,7008-0,7024 |
| LR | regParam=0,1, elasticNet=0,5 | 0,6723 |
| RF | 50 drzew, głęb. 6 | 0,7126 |
| RF | 100 drzew, głęb. 10 | 0,7254 |
| RF | **100 drzew, głęb. 14** | **0,7274** |

Tabela pokazuje wybrane konfiguracje, pełne wyniki wszystkich 12 kombinacji są w outputs/classification/cv_results.csv. Liczba drzew ma niewielki wpływ (głębokość 14: 0,7262 dla 50 drzew vs 0,7274 dla 100), a decydująca jest głębokość. W LR przy `regParam=0` parametr elasticNetParam nie ma znaczenia (oba warianty 0,7031).

Przy dużej próbie regresja logistyczna się nie przeucza, więc regularyzacja tylko pogarsza wynik. W lesie głębokość 6 jest za mała, a 100 drzew z głębokością 14 daje najlepszy wynik CV.

### Wyniki na zbiorze testowym

Najlepsze konfiguracje z CV oceniane są raz na wydzielonym teście.

| Miara | LR | RF |
|---|---:|---:|
| AUC-ROC | 0,7042 | **0,7320** |
| AUC-PR | 0,4124 | **0,4680** |
| accuracy | 0,6656 | **0,7071** |
| F1 ważone | 0,6903 | **0,7245** |
| precyzja casual | 0,3573 | **0,3974** |
| czułość casual | **0,6111** | 0,5883 |
| F1 casual | 0,4510 | **0,4744** |

<table>
<tr>
<td width="31%">

<img src="../outputs/classification/figures/roc_curves.png" alt="Krzywe ROC"/>

<p><em>Krzywe ROC na zbiorze testowym</em></p>

</td>
<td width="68%">

<img src="../outputs/classification/figures/test_comparison.png" alt="Porównanie modeli" />

<p><em>Porównanie miar obu modeli na teście</em></p>

</td>
</tr>
</table>

Macierz pomyłek (113 642 przejazdów testowych):

| | LR: casual | LR: member | RF: casual | RF: member |
|---|---:|---:|---:|---:|
| faktycznie casual | 15 605 | 9 930 | 15 023 | 10 512 |
| faktycznie member | 28 069 | 60 038 | 22 777 | 65 330 |

Klasyfikator większościowy („zawsze member”) ma accuracy ≈ 0,78, ale w ogóle nie wykrywa `casual`. Dlatego przy wagach klas istotne są AUC i F1 dla klasy okazjonalnej, a nie sama trafność. Wyniki testowe są bliskie CV, więc modele nie są przeuczone.

### Interpretacja cech

Las losowy wskazuje, że najważniejsze są **czas przejazdu (~22%)** i **prędkość (~20%)**, potem dystans, dzień tygodnia i lokalizacja. To zgadza się ze statystykami: klienci okazjonalni jeżdżą dłużej i wolniej.

<img src="../outputs/classification/figures/rf_feature_importance.png" alt="Ważność cech RF" width="480" />

<p><em>Ważność cech w lesie losowym</em></p>

### Wybór rozwiązania, ograniczenia i znaczenie

Modelem końcowym jest **las losowy (100 drzew, maxDepth=14)** - wybrany na podstawie CV, potwierdzony na teście, wyraźnie lepszy w AUC-PR. Regresja logistyczna jest prostsza do wyjaśnienia, ale traci ok. 3 punkty AUC.

Ograniczenia: 
- dystans liczony jako odległość w linii prostej między stacjami, więc jest krótszy niż rzeczywista trasa po ulicach,
- próg decyzji 0,5 przy wagach klas zwiększa wykrywanie `casual` (czułość), ale kosztem większej liczby fałszywych wskazań (niższa precyzja),
- model uczony na danych z lata 2024 może działać gorzej po zmianie oferty lub zachowań klientów.

Praktycznie model nadaje się do **szacowania udziału `casual` w danym miejscu i czasie** (kampanie, obsługa stacji), ale nie stanowi on pewnej oceny pojedynczej osoby.



## 7. Problem 2 - grupowanie stacji

Celem jest podział **stacji** na typy według charakteru ruchu (uczenie nienadzorowane - bez etykiety do przewidzenia).

### Przygotowanie danych

Z przejazdów budowany jest w Sparku jeden wiersz na stację startową. Pomijane są stacje `unknown` oraz stacje z mniej niż 500 przejazdami (udziały z małej liczby są niestabilne). Zostaje **2097 stacji**.

Każda stacja ma 9 cech: `log_rides`, udział `casual` i e-bike, średni czas i dystans, udział weekendu, szczyt poranny (7:00-9:00 w dni robocze), szczyt popołudniowy (16:00-19:00) oraz udział powrotów na tę samą stację. Cechy mają różne jednostki, a KMeans liczy odległości, więc stosowany jest `StandardScaler`.

**Współrzędne geograficzne nie wchodzą do algorytmu** - grupowanie jest po zachowaniu ruchu, a mapa rysowana jest dopiero po przypisaniu klastra.

### Dobór liczby klastrów i porównanie algorytmów

Dla KMeans i BisectingKMeans sprawdzane jest k = 3,…,8. Główna miara to **silhouette** (im wyżej, tym klastry bardziej zwarte i oddzielone), a pomocniczo WSSSE.

| k | KMeans silh. | Bisecting silh. |
|---:|---:|---:|
| 3 | 0,330 | 0,238 |
| 4 | **0,353** | **0,280** |
| 5 | 0,330 | 0,184 |
| 6-8 | ≤0,28 | ≤0,21 |

<img src="../outputs/clustering/figures/k_selection.png" alt="Wybór k" width="700" />

<p><em>Silhouette i WSSSE w zależności od k</em></p>

WSSSE maleje wraz z k dla obu metod. Dla KMeans krzywa spada równomiernie i nie ma wyraźnego łokcia. Dla BisectingKMeans największy spadek jest między k=3 a k=4, potem krzywa się wypłaszcza. WSSSE nie wskazuje więc jednoznacznie k, ale nie przeczy wyborowi k=4 z silhouette.

Dla obu metod najlepsze jest k=4, ale KMeans ma wyższy silhouette (0,353 vs 0,280). BisectingKMeans dzieli hierarchicznie i nie poprawia wcześniejszych cięć, stąd słabsza zwartość.

### Profile klastrów (KMeans, k=4)

| Klaster | Stacje | Śr. przejazdy | Casual | E-bike | Czas | Weekend | Szczyt rano | Powroty |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 dojazdowe | 1024 | 14 463 | 20% | 65% | 12,5 | 27% | 13% | 2% |
| 1 mieszane | 527 | 5 787 | 31% | 72% | 16,1 | 31% | 10% | 4% |
| 2 peryferyjne | 529 | 1 869 | 28% | 85% | 13,3 | 26% | 11% | 6% |
| 3 rekreacyjne | 17 | 8 927 | 50% | 51% | 27,1 | 43% | 4% | 24% |

<img src="../outputs/clustering/figures/cluster_profiles.png" alt="Profile klastrów" width="560" />

<p><em>Profile klastrów (odchylenie cech od średniej)</em></p>

- **Klaster 0** - duże stacje dojazdowe: dużo ruchu, mało `casual`, wyraźne szczyty.
- **Klaster 1** - stacje mieszane: więcej rekreacji i dłuższe przejazdy niż w centrum dojazdowym.
- **Klaster 2** - peryferie: mały ruch, najwyższy udział e-bike.
- **Klaster 3** - stacje rekreacyjne/turystyczne (m.in. Central Park S & 6 Ave, 7 Ave & Central Park South, Roosevelt Island, Soissons Landing): połowa klientów okazjonalnych, bardzo długi czas, dużo weekendów i powrotów.

<img src="../outputs/clustering/figures/stations_map.png" alt="Mapa stacji" width="400" />

<p><em>Stacje na mapie NYC według klastrów KMeans (k=4)</em></p>

### Wybór rozwiązania, ograniczenia i znaczenie

Modelem końcowym jest **KMeans z k=4**: najwyższy silhouette i czytelne typy stacji. BisectingKMeans (k=4) daje podobny, ale mniej czytelny podział. Po najlepszym dopasowaniu klastrów 1:1 ok. 67% stacji (1409 z 2097) trafia do odpowiadających sobie grup obu algorytmów. Pełna tabela krzyżowa jest w `outputs/clustering/algorithm_crosstab.csv`.

Główne różnice:
- Stacje dojazdowe: z 1024 stacji 775 trafia do jednego klastra Bisecting, a 248 do drugiego. Te dwa klastry różnią się głównie udziałem szczytu popołudniowego (22% vs 31%).
- Stacje peryferyjne: obie metody wydzielają je zgodnie (446 z 529 stacji).
- Stacje rekreacyjne: wszystkie 17 trafia w Bisecting do jednego klastra, ale razem z 188 stacjami mieszanymi. Ten klaster ma 210 stacji i udział casual 35%, a nie 50%. Bisecting nie wydziela więc stacji rekreacyjnych osobno, a KMeans tak, co jest praktycznie bardziej użyteczne.


Ograniczenia: 
- silhouette ≈ 0,35 oznacza strukturę umiarkowaną (typy stacji przechodzą w siebie płynnie), 
- cechy to średnie z 4 miesięcy, 
- KMeans preferuje zwarte, kuliste klastry o zbliżonej wielkości, a grupa rekreacyjna (klaster 3) jest mała (17 stacji), więc może być wrażliwa na losową inicjalizację (stabilności dla innych ziaren nie sprawdzano).
- cechy stacji liczone są tylko z przejazdów, które się na niej zaczynają. Przyjazdy, a więc np. nierównowaga rowerów (stacje, które się opróżniają lub zapełniają), nie są uwzględnione.

W praktyce wyniki pomagają planować obsługę sieci: na stacjach dojazdowych (klaster 0) w godzinach szczytu trzeba częściej przewozić rowery między stacjami; na stacjach rekreacyjnych (klaster 3) przyda się większa pojemność w weekendy i informacja dla turystów; na stacjach peryferyjnych (klaster 2), gdzie dominują e-bike, ważniejsze jest regularne ładowanie i wymiana baterii.



## 8. Cache / persist

W Sparku ten sam DataFrame bywa używany wielokrotnie (np. kolejne filtry przy czyszczeniu, wiele agregacji w statystykach, foldy walidacji krzyżowej, kilka wartości `k` w grupowaniu). Żeby nie czytać danych od zera za każdym razem, wywoływane jest `persist(MEMORY_AND_DISK)` - wynik jest trzymany w pamięci, a gdy zabraknie miejsca to na dysku. Po zakończeniu pracy na danym zbiorze wywoływane jest `unpersist()`, żeby zwolnić zasoby.

Wybrano MEMORY_AND_DISK zamiast MEMORY_ONLY, bo ~19 mln wierszy nie mieści się pewnie w pamięci drivera (8 GB, spark.driver.memory w config.json). Przy braku miejsca Spark zrzuca część partycji na dysk zamiast liczyć je od nowa.

## 9. Powtarzalność

Eksperyment jest powtarzalny tzn. wszystkie ustawienia (miesiące, reguły czyszczenia, frakcja próby, podział train/test, siatki parametrów) są w `config.json`, a ziarno losowości ustawione na **42** (próbkowanie, split, CV, las losowy, KMeans). Wytrenowane modele zapisywane są w `models/`, a metryki i tabele w `outputs/`. Skrypt `06_load_models.py` wczytuje modele z dysku i ponownie liczy ocenę - wyniki są takie same jak przy treningu.



## 10. Wnioski

1. Pipeline Spark: ~19 mln przejazdów -> czyszczenie (0,45%) -> statystyki -> 2 problemy ML.
2. **Klasyfikacja:** RandomForest lepszy od LogisticRegression (AUC 0,732 vs 0,704). Casual jeździ dłużej i wolniej, zachowania mocno się nakładają, więc model nadaje się do udziałów, ale nie do pewnej klasyfikacji osoby.
3. **Grupowanie:** KMeans k=4 lepszy od BisectingKMeans - wyróżnia stacje dojazdowe, mieszane, peryferyjne i rekreacyjne.
4. Wyniki wspierają planowanie rozmieszczenia rowerów na stacjach, ładowania e-bike i kampanii abonamentowych.



## 11. Instrukcja uruchomienia

**Środowisko:** Python 3.11/3.12, Java 17, biblioteki z `requirements.txt` (`pyspark==3.5.5`, pandas, matplotlib). Zalecane: Google Colab.

Należy umieścić katalog projektu w środowisku uruchomieniowym (upload, archiwum, dysk - dowolnie), tak aby zawierał `scripts/`, `config.json` i `requirements.txt`. Folderu `data/` nie trzeba wgrywać.

```python
%cd /sciezka/do/katalogu/projektu

!apt-get install -y -qq openjdk-17-jre-headless > /dev/null
!pip install -q -r requirements.txt

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
os.environ["DATA_DIR"] = "/content/data"
```

```python
!python scripts/01_download_data.py
!python scripts/02_prepare_data.py
!python scripts/03_statistics.py
!python scripts/04_classification.py
!python scripts/05_clustering.py
!python scripts/06_load_models.py
```

Surowe i czyste dane trafiają do `DATA_DIR`. Wyniki i modele - do `outputs/` oraz `models/` w katalogu projektu. Szczegóły także w `README.md`.

