# LiveReport: podgląd analizy na żywo

LiveReport pozwala pokazać studentowi postęp i wyniki analizy w przeglądarce, zanim skończy się cała ocena.

Działa to tak:
- Kod analizy wrzuca pliki (JSON, obrazy, tekst...) do folderu w chmurze.
- Na stronie `report.html` jest klasa JS `LiveReport`, czyli mini biblioteka do odczytu tego folderu. Widok strony korzysta z niej i decyduje, kiedy pobierać dane. Przykładowy widok pobiera je przy otwarciu i po kliknięciu „Refresh”; cykliczne pobieranie dopisujemy sami.
- Folder nazywa się tak jak **hash zestawu zdjęć**, liczony z ich adresów URL. Dzięki temu link do raportu można policzyć od razu w preview, bez pobierania zdjęć, a analiza trafi potem do tego samego folderu.
- Foldery nieużywane dłużej niż 60 dni opróżnia w tle **sprzątacz**.

W folderze są trzy pliki:

| plik | co to jest |
|---|---|
| `live_report.py` | biblioteka do zapisu (Python, jedna klasa `LiveReport`) |
| `report.html` | strona raportu: klasa JS `LiveReport` do odczytu + przykładowy widok do rozbudowy |
| `live_report_test.py` | testy (uruchamia je CI razem z resztą) |

## Jak to działa krok po kroku

1. `LiveReport.init(zdjęcia)` liczy hash ze wszystkich podanych zdjęć, np. `8528da50a3a1fd8b259d`. Można też podać hash policzony wcześniej (`report_hash=`).
2. W chmurze powstaje folder `<root>/<hash>/`. Domyślny `<root>` to `eduvision/gearbox-live`.
   - Jeśli folder już był (ten sam zestaw zdjęć wysłany ponownie), jego zawartość jest **usuwana**.
   - Gdy chmura nie pozwala usuwać, pliki są **nadpisywane pustą zawartością**.
3. Przy każdym `init` biblioteka sprawdza, czy `<root>/report.html` w chmurze jest taki sam jak lokalny plik. Jeśli go nie ma albo jest starszy, wysyła nowy. Raport jest jeden, wspólny dla wszystkich zestawów, i leży w folderze głównym, a nie w folderze z hashem.
4. `upload(nazwa, dane)` zapisuje plik w folderze z hashem i dopisuje go do spisu `index.json`.
5. W tle startuje sprzątacz starych folderów (niżej: „Sprzątacz”).
6. `report_url()` zwraca link w postaci `.../report.html?hash=<hash>`. Na stronie klasa JS `LiveReport` czyta `<hash>/index.json` i pliki, a widok je pokazuje.

Układ w chmurze:

```
eduvision/gearbox-live/
├── report.html                      ← strona (jedna dla wszystkich)
├── 8528da50a3a1fd8b259d/            ← folder jednego zestawu zdjęć
│   ├── index.json                   ← spis plików (prowadzi go LiveReport)
│   ├── status.json                  ← stan analizy (live.status(...))
│   ├── photos/IMG_1.jpg
│   └── etap1/wynik.json
├── 3f0c.../
└── _days/                           ← dziennik sprzątacza
    ├── 2026-12-12.json              ← hashe zestawów z tego dnia
    └── cleaned.json                 ← do którego dnia już posprzątano
```

**Po co `index.json`?** Przeglądarka nie może listować bucketu S3, bo do tego potrzebne są klucze AWS. Dlatego Python prowadzi spis plików, a strona go czyta.

## Szybki start w chmurze (AWS Lambda)

Na Lambdzie nic nie trzeba konfigurować. Biblioteka używa tego samego bucketu co obrazy w feedbacku (`S3_BUCKET_URI` i klucze AWS z roli Lambdy).

```python
from evaluation_function.live_report.live_report import LiveReport

live = LiveReport.init([
    "https://example.com/IMG_1.jpg",       # adres URL
    "C:/zdjecia/IMG_2.jpg",                # ścieżka do pliku
    ("IMG_3.jpg", bajty_zdjecia),          # (nazwa, bajty), np. z inputs.load_images()
])

print(live.hash)            # 8528da50a3a1fd8b259d
print(live.report_url())    # https://<bucket>.s3.eu-west-2.amazonaws.com/eduvision/gearbox-live/report.html?hash=8528da50a3a1fd8b259d

live.status("Etap 1: szukam części", progress=0.2)
live.upload("etap1/czesci.json", {"engine": True, "big_gear": False})
live.upload("etap1/maska.png", maska_numpy)       # obraz z OpenCV (BGR)
live.status("Gotowe", progress=1.0, done=True)
```

W innym module tej samej analizy nie trzeba przekazywać obiektu. Wystarczy:

```python
live = LiveReport.get()          # instancja utworzona przez init()
live.upload("etap2/fit.txt", "rms = 0.8 mm")
```

**Singleton:** w jednym procesie jest jedna bieżąca instancja. Kolejne `init(...)`, czyli następne zgłoszenie, ją zastępuje.

## Tryb lokalny (praca na własnym komputerze)

Bez chmury i bez kluczy AWS: pliki trafiają do folderu na dysku, a mały serwer HTTP podaje je stronie.

```python
live = LiveReport.init(["IMG_1.jpg", "IMG_2.jpg"], local=True, local_dir="C:/eduvision-live")
live.upload("etap1/wynik.json", {"ok": True})
print(live.report_url())   # http://127.0.0.1:8765/report.html?hash=8528da50a3a1fd8b259d
```

- `local_dir` jest opcjonalny. Bez niego pliki trafią do `<temp>/eduvision-live`.
- Tryb lokalny można też włączyć bez zmiany kodu zmienną `EDUVISION_LIVE_LOCAL=1`. Tak samo zadziała uruchomienie całej funkcji oceniającej lokalnie.
- Serwer startuje sam, jako osobny proces w tle. Działa także po zakończeniu programu, więc link otworzysz później. Sam się wyłącza po godzinie bez zapytań (`EDUVISION_LIVE_IDLE_S`).
- Jeśli port 8765 jest zajęty, serwer bierze następny wolny (8766...). Link z `report_url()` zawsze ma właściwy port.
- Zatrzymanie serwera: `python live_report.py stop` albo `LiveReport.stop_local_server()`.
- Ręczny start, np. żeby obejrzeć stare wyniki: `python live_report.py serve --dir C:/eduvision-live`.

## Wszystkie metody

| metoda | co robi |
|---|---|
| `LiveReport.init(zdjęcia, local=, local_dir=, port=, root=, reset=True, report_hash=, keep_days=)` | tworzy instancję: hash, folder (czyszczony, jeśli był), aktualny `report.html`; `reset=False` dołącza do istniejącego folderu bez czyszczenia, np. drugi proces tej samej analizy; `report_hash` to hash policzony wcześniej z adresów; `keep_days` ustawia sprzątacza |
| `LiveReport.get()` | bieżąca instancja |
| `LiveReport.photo_hash(zdjęcia)` | *statyczna*; hash zestawu (20 znaków hex); adresów URL nie pobiera |
| `LiveReport.image_hash(zdjęcie)` | *statyczna*; klucz jednego zdjęcia (64 znaki hex), do diagnostyki |
| `LiveReport.link(zdjęcia albo hash, publish=False)` | link do raportu **bez** tworzenia i czyszczenia folderu, np. w preview; `publish=True` makes sure `report.html` is in the storage first, so the link works before the first analysis |
| `live.report_url()` | link do raportu z `?hash=` tego zestawu |
| `live.upload(nazwa, dane, content_type=None)` | zapis pliku; zwraca jego adres; ta sama nazwa nadpisuje plik |
| `live.status(komunikat, progress=None, done=False, **pola)` | zapis `status.json`, który strona pokazuje na górze z paskiem postępu |
| `live.upload_photos(max_side=1600)` | zmniejszone kopie zdjęć zestawu do `photos/` |
| `live.list()` | lista plików: `name`, `size`, `type`, `updated`, `revision`, `url` |
| `live.read(nazwa)` / `read_text` / `read_json` | odczyt pliku |
| `live.delete(nazwa)` | usunięcie; zwraca `"deleted"` albo `"emptied"` (nadpisany pustą zawartością) |
| `live.clear()` | czyści cały folder |
| `live.url(nazwa)`, `live.folder_url()` | adresy pliku i folderu |
| `live.hash`, `live.existed`, `live.local` | hash zestawu, czy folder już był, czy tryb lokalny |
| `live.cleaner` | sprzątacz: `emptied` (ile folderów opróżnił), `error`, `join()` (czekanie, do testów) |

Błędy zgłaszane są jako `LiveReportError`. Analiza nie powinna się przez nie wywracać, więc wywołania LiveReport w funkcji oceniającej warto objąć `try/except`.

**Zdjęcia** można podać pojedynczo albo jako listę, w postaci:
- adresu URL,
- data URI,
- ścieżki do pliku albo do folderu (wtedy brane są wszystkie zdjęcia z folderu),
- bajtów albo pary `(nazwa, bajty)`,
- obrazu PIL,
- tablicy numpy w kolorach BGR, jak z OpenCV.

**Dane do `upload`:**

| dane | zapisane jako |
|---|---|
| `bytes` | bez zmian; typ wg rozszerzenia nazwy |
| `str` | tekst UTF-8 |
| `dict` / `list` / liczba | JSON |
| `pathlib.Path` | zawartość pliku z dysku |
| obraz PIL / numpy | PNG, albo JPEG/WEBP wg rozszerzenia nazwy |

Nazwy mogą mieć podfoldery (`etap1/maska.png`). Znaki inne niż `A-Z a-z 0-9 . _ -` zamieniane są na `_`. Nazwa `index.json` jest zarezerwowana.

## Strona report.html

Link wygląda tak: `report.html?hash=<hash>`. Przy otwarciu strony z dysku można dodać `server=<adres>`.

Strona ma dwie części, każda w osobnym bloku `<script>`:

1. **`<script id="live-report-lib">`: klasa `LiveReport`.** To mini biblioteka do odczytu danych zestawu, odpowiednik `live_report.py`: Python zapisuje, JS czyta. Nie ma zależności i **sama niczego nie odświeża**.
2. **`<script id="live-report-view">`: przykładowy widok.** Korzysta wyłącznie z klasy. Pobiera dane raz po otwarciu i po kliknięciu „Refresh”. Ten blok zastępujemy własnym widokiem.

### Klasa JS `LiveReport`

```js
const report = new LiveReport();     // hash z ?hash= w adresie strony
// albo: new LiveReport({ hash: "8528da50a3a1fd8b259d" })

report.hash      // "8528da50a3a1fd8b259d"
report.valid     // czy hash jest poprawny
report.mode      // "cloud" | "local" | "file" (skąd otwarto stronę)
report.local     // true dla "local" i "file"

const files = await report.list();   // [{name, type, size, updated, revision}] albo null (folderu jeszcze nie ma)
const status = await report.status();                 // status.json albo null
const wynik = await report.readJson("etap1/wynik.json");
const tekst = await report.readText("notes.txt");
const blob = await report.read("photos/IMG_1.jpg");    // Blob
img.src = report.url("photos/IMG_1.jpg", file.revision);

LiveReport.kindOf(file)            // "image" | "json" | "text" | "html" | "other"
LiveReport.changes(stare, nowe)    // {added: [plik], changed: [plik], removed: [nazwa]}
```

- Błędy HTTP rzucane są jako `Error` z polem `status`, np. `error.status === 404`.
- `list()` i `status()` zwracają `null`, gdy folderu albo pliku jeszcze nie ma. Tak jest np. wtedy, gdy link z preview otwarto przed startem analizy.

Skąd klasa bierze dane, zależy od tego, jak otwarto stronę:

| `mode` | jak otwarto stronę | skąd lista plików |
|---|---|---|
| `cloud` | z bucketu | `<hash>/index.json` (przeglądarka nie może listować S3) |
| `local` | z mini serwera (`127.0.0.1` / `localhost`) | prawdziwa zawartość folderu (`/__list__`, także pliki wrzucone ręcznie), w kolejności z `index.json` |
| `file` | z dysku (`file://`) | jak `local`, z serwera `?server=` (domyślnie `http://127.0.0.1:8765/`) |

**Bez cache.** Każde pobranie ma `cache: "no-store"` i parametr `?t=<czas>`. Pliki w chmurze mają też nagłówek `Cache-Control: no-store`. `url(nazwa, revision)` daje adres, który zmienia się tylko po zmianie pliku. Przydaje się to do `<img>`: obraz nie jest pobierany ponownie bez potrzeby.

### Przykład cyklicznego pobierania

```js
const report = new LiveReport();
let previous = [];

async function tick() {
  const files = (await report.list()) ?? [];        // null = analiza jeszcze nie ruszyła
  const { added, changed, removed } = LiveReport.changes(previous, files);
  for (const file of [...added, ...changed]) {
    if (LiveReport.kindOf(file) === "json") {
      const data = await report.readJson(file.name);
      // ... pokaż data
    }
  }
  // ... usuń z widoku pliki z listy removed
  previous = files;
  const status = await report.status();
  if (!status?.done) setTimeout(tick, 3000);         // koniec analizy = koniec pobierania
}
tick();
```

Napisy w przykładowym widoku są po angielsku, jak feedback dla studentów.

## Hash zdjęć

Każde zdjęcie ma swój klucz:

| zdjęcie | z czego liczony jest klucz |
|---|---|
| adres URL | z samego adresu, bez pobierania. Protokół i parametry podpisu (`X-Amz-*`, `Signature`, `Expires`...) są pomijane, bo zmieniają się przy każdym podpisaniu |
| plik, bajty, data URI, obraz | z dokładnych pikseli po obrocie z EXIF |

Klucze są sortowane (kolejność zdjęć nie ma znaczenia) i łączone przez SHA-256. Pierwsze 20 znaków to hash zestawu.

**Dlaczego adres?** Pole „Images” platformy wysyła każde zdjęcie do chmury pod nowym, losowym adresem i ten sam adres przekazuje do preview i do oceny. Wynika z tego, że:
- Dwóch uczniów ze zdjęciami tego samego przedmiotu, nawet identycznymi, ma różne hashe.
- Preview i ocena liczą ten sam hash, choćby rozdzielczość zdjęcia zmieniła się po drodze.
- Hash powstaje od razu, bez pobierania i dekodowania zdjęć.

**W funkcji oceniającej** hash liczy jedno miejsce: `inputs.report_hash(response)`. Preview i ocena muszą używać właśnie tej funkcji. Ocena po pobraniu zdjęć ma już tylko bajty, dlatego gotowy hash idzie dalej jako `report_hash`.

Uwagi:
- Adres i pobrane z niego bajty dają **różne** hashe. W obu miejscach trzeba podać zdjęcia w tej samej postaci.
- Zdjęcie wysłane drugi raz dostaje nowy adres, więc i nowy folder.
- Zdjęcie bez adresu w innej rozdzielczości albo po kompresji JPEG to inne piksele, czyli inny hash.
- Wcześniejsza wersja (hash percepcyjny 8×8) myliła podobne zdjęcia różnych uczniów, a start analizy czyścił wtedy cudzy folder.

## Sprzątacz

Każdy `init` uruchamia w tle wątek, który opróżnia foldery **nieużywane dłużej niż 60 dni**: wszystkie ich pliki nadpisuje pustą zawartością. Okres ustawia `EDUVISION_LIVE_KEEP_DAYS` (`0` wyłącza sprzątanie).

Jak działa:
1. Bucketu nie wolno listować, więc każdy `init` dopisuje swój hash do dziennika dnia `_days/<data>.json`.
2. Sprzątacz bierze kolejne dzienniki starsze niż 60 dni i opróżnia zapisane w nich foldery.
3. Folder użyty ponownie w międzyczasie zostaje. Liczy się ostatnie użycie.
4. Po skończonym dniu zapisuje datę w `cleaned.json`. Następne zgłoszenia już go nie sprawdzają.

Dlaczego nie przeszkadza:
- To wątek-demon z własnym połączeniem. `init` i `upload` na niego nie czekają, a koniec procesu go ucina.
- Przerwany w połowie dokończy przy następnym zgłoszeniu.
- Błąd trafia tylko do logu (`[eduvision] live report: ...`).
- Gdy nie ma czego sprzątać, kosztuje 3 krótkie zapytania na zgłoszenie.

Czego nie rusza:
- strony `report.html` i modeli 3D,
- folderów sprzed wprowadzenia dziennika (12.12.2026),
- obrazów z feedbacku i oryginałów zdjęć wysłanych przez platformę, bo leżą poza `<root>`.

Sprząta się tylko przy okazji zgłoszeń: gdy przez dłuższy czas nikt nic nie wysyła, stare foldery czekają do następnego.

## Usuwanie i uprawnienia w chmurze

Biblioteka sama sprawdza, co wolno roli Lambdy:

| operacja | gdy wolno | gdy nie wolno |
|---|---|---|
| zapis | `upload` działa | błąd `LiveReportError` |
| usuwanie (`s3:DeleteObject`) | plik znika | plik nadpisywany pustą zawartością, `delete()` zwraca `"emptied"` |
| listowanie (`s3:ListBucket`) | `clear()` czyści też pliki spoza spisu | czyszczone są pliki ze spisu `index.json` |

Co zostało sprawdzone:
- **Emulator AWS (moto)**, który weryfikuje podpisy i polityki IAM. Sprawdzone dwa warianty uprawnień: pełne oraz tylko zapis i odczyt. Oba działają. W drugim wariancie sprawdzono też sprzątacza, w kontenerze funkcji podczas prawdziwej analizy.
- **The real Lambda Feedback bucket (staging):** writing, reading and the cleaner's journal work (checked 2026-12-16 on real submissions). Whether the role may delete and list files has not been checked; see `live._store.can_delete` and `live._store.can_list`.

## Zmienne środowiskowe

| zmienna | domyślnie | znaczenie |
|---|---|---|
| `S3_BUCKET_URI`, `AWS_*` | ustawia Lambda | bucket i klucze (te same co dla obrazów feedbacku) |
| `EDUVISION_LIVE_ROOT` | `eduvision/gearbox-live` | folder w buckecie; np. osobny dla staging i produkcji |
| `EDUVISION_LIVE_KEEP_DAYS` | `60` | po ilu dniach bez użycia sprzątacz opróżnia folder; `0` = nigdy |
| `EDUVISION_LIVE_LOCAL` | — | `1` = tryb lokalny |
| `EDUVISION_LIVE_DIR` | `<temp>/eduvision-live` | folder trybu lokalnego |
| `EDUVISION_LIVE_PORT` | `8765` | port mini serwera |
| `EDUVISION_LIVE_IDLE_S` | `3600` | po ilu sekundach bez zapytań serwer się wyłącza |

## Wiersz poleceń

```bash
python live_report.py hash IMG_1.jpg IMG_2.jpg          # hash zestawu
python live_report.py hash --each IMG_1.jpg IMG_2.jpg   # klucz każdego zdjęcia osobno
python live_report.py demo IMG_1.jpg --local            # przykładowy raport, wypisuje link
python live_report.py serve --dir C:/eduvision-live     # mini serwer na pierwszym planie
python live_report.py stop                              # zatrzymanie mini serwera
```

## How the evaluation function uses it

Everything is connected:

| step | where | what the student gets |
|---|---|---|
| photos uploaded | `preview.py` → `progress.report_link(response)` | a link to the live report, with a note that the results appear there after submitting |
| analysis running | `evaluation.py` → `progress.py` | the report page shows each step as it finishes |
| analysis finished | `feedback.py`, `report` item | the same link in the final feedback |

The preview and the evaluation both use `inputs.report_hash(response)`, so both links lead to the same folder.

The **preview** shows the link only when it will work. There is no link when:
- there are no photos, or one of them cannot be read,
- live reports are turned off (`EDUVISION_LIVE=0`, or no `S3_BUCKET_URI`),
- the storage fails or does not answer within `LINK_TIMEOUT_S` (15 s).

The reason is written to the log (`[eduvision] progress: no report link: ...`), and the student still sees the number of photos.

The **final feedback** shows the link only when the last state of the report was saved.

## Ograniczenia i uwagi

- **Bucket jest publiczny do odczytu.** Każdy, kto ma link, zobaczy pliki. Hash trudno zgadnąć, ale da się go policzyć, znając adresy zdjęć. Nie wrzucaj danych osobowych.
- **Jedna analiza na zestaw zdjęć naraz.** Drugi `init` z tymi samymi zdjęciami czyści folder pierwszego. Kilka procesów tej samej analizy może pisać do jednego folderu, jeśli drugi użyje `reset=False`.
- **Produkcja na GCP (Cloud Run).** Tryb chmurowy obsługuje tylko S3. Jeśli produkcja dostanie `GCS_BUCKET` zamiast `S3_BUCKET_URI`, trzeba dopisać obsługę GCS.
- **Różne wersje kodu z tym samym `root`** (np. staging i produkcja w jednym buckecie) nadpisywałyby sobie nawzajem `report.html`. Wtedy ustaw im różne `EDUVISION_LIVE_ROOT`.
- **Koszt cyklicznego pobierania.** Jeden `list()` w chmurze to jedno zapytanie GET. Co 3 s daje to około 1200 zapytań na godzinę na otwartą kartę, czyli w S3 ułamki centa.
