"""
LiveReport — podgląd na żywo: pliki z analizy w chmurze + strona report.html.

W skrócie:
    1. LiveReport.init(zdjęcia) liczy hash zestawu zdjęć — z ich adresów
       URL (każdy upload ma własny adres, więc nawet bardzo podobne zdjęcia
       dwóch uczniów się nie pomylą), a dla zdjęć bez adresu — z pikseli.
    2. W magazynie (S3, jak obrazy w feedbacku, albo folder na dysku
       w trybie lokalnym) powstaje folder o nazwie hasha. Jeśli już był,
       jego zawartość jest usuwana (gdy nie wolno usuwać — nadpisywana
       pustą).
    3. upload(nazwa, dane) wrzuca dowolny plik do tego folderu i dopisuje go
       do spisu index.json; list() / read() pozwalają go wylistować
       i odczytać.
    4. report_url() zwraca link report.html?hash=<hash>; na stronie klasa
       LiveReport (JS — odpowiednik tej klasy do odczytu) pobiera spis
       i pliki; kiedy i jak często — decyduje widok strony.
    5. W tle sprzątacz opróżnia foldery nieużywane dłużej niż 60 dni
       (EDUVISION_LIVE_KEEP_DAYS). Nie wstrzymuje analizy.

Układ w magazynie (root domyślnie "eduvision/gearbox-live"):
    <root>/report.html             strona — jedna wspólna dla wszystkich
    <root>/<hash>/index.json       spis plików (prowadzi go LiveReport)
    <root>/<hash>/<twoje pliki>
    <root>/_days/<data>.json       dziennik sprzątacza: hashe z danego dnia

Plik jest samodzielny (Pillow, numpy, requests; dla S3 także botocore —
instalowany razem z lf_toolkit). Instrukcja z przykładami: README.md obok.
Uruchomiony jako skrypt: python live_report.py --help.
"""

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# Strona raportu GearBox (evaluation_function/report/) — wspólna dla
# wszystkich zestawów: report.html + modele części do widoku 3D.
REPORT_DIR = Path(__file__).resolve().parent.parent / "report"
REPORT_FILE = REPORT_DIR / "report.html"
STATIC_PATTERNS = ("report.html", "models/*.stl")
STATIC_MANIFEST = "static.json"   # skróty wgranych plików strony
REPORT = "report.html"
INDEX = "index.json"
STATUS = "status.json"

DEFAULT_ROOT = "eduvision/gearbox-live"
DEFAULT_PORT = 8765
DEFAULT_IDLE_S = 3600          # lokalny serwer kończy się po godzinie ciszy
NO_CACHE = "no-store, no-cache, max-age=0, must-revalidate"
SERVER_APP = "eduvision-live"

# Hash zestawu zdjęć (zmiana sposobu liczenia = inne identyfikatory, więc
# też zmiana HASH_VERSION).
HASH_VERSION = "v2"
HASH_LENGTH = 20               # znaki hex identyfikatora zestawu (80 bitów)
# Parametry podpisu w adresie (S3, GCS, CloudFront) — zmieniają się przy
# każdym podpisaniu, choć plik jest ten sam; nie wchodzą do hasha.
SIGNATURE_PARAMS = re.compile(
    r"^(x-amz-.*|x-goog-.*|awsaccesskeyid|googleaccessid|signature|expires"
    r"|key-pair-id|policy)$", re.I)

# Sprzątacz starych folderów.
KEEP_DAYS = 60                 # domyślnie; EDUVISION_LIVE_KEEP_DAYS, 0 = wył.
DAYS = "_days"                 # <root>/_days/<data>.json: hashe z tego dnia
DAYS_DONE = f"{DAYS}/cleaned.json"   # do którego dnia już posprzątano
DAYS_START = date(2026, 12, 12)      # wcześniej dziennika nie było

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif",
                    ".tiff", ".heic", ".heif"}
TIMEOUT_S = 30


class LiveReportError(Exception):
    """Błąd LiveReport (magazyn niedostępny, brak pliku, złe zdjęcie...)."""


# ======================================================== klasa główna

class LiveReport:
    """
    Singleton: LiveReport.init(...) tworzy instancję dla zestawu zdjęć,
    LiveReport.get() zwraca ją w dowolnym miejscu kodu. Kolejne init(...)
    (następne zgłoszenie) zastępuje poprzednią instancję.

        live = LiveReport.init(["IMG_1.jpg", "https://.../IMG_2.jpg"])
        live.upload("etap1/wynik.json", {"ok": True})
        print(live.report_url())

    Zdjęcia: adres URL, data URI, ścieżka do pliku albo folderu ze
    zdjęciami, bajty, (nazwa, bajty), obraz PIL, tablica numpy (BGR, jak
    z OpenCV) — pojedynczo albo jako lista.

    Opcje:
        local      True — folder na dysku + mini serwer zamiast chmury
                   (domyślnie zmienna EDUVISION_LIVE_LOCAL=1)
        local_dir  folder trybu lokalnego (domyślnie EDUVISION_LIVE_DIR,
                   a bez niej <temp>/eduvision-live)
        port       port mini serwera (domyślnie 8765; zajęty -> następny)
        root       folder w buckecie (domyślnie EDUVISION_LIVE_ROOT albo
                   "eduvision/gearbox-live")
        reset      True — wyczyść folder, jeśli już istnieje; False —
                   dołącz do istniejącego (np. drugi proces tej samej
                   analizy)
        report_hash  gotowy hash (z photo_hash), gdy został policzony
                   wcześniej z adresów zdjęć, a tu są już tylko bajty
        keep_days  po ilu dniach sprzątacz opróżnia stare foldery
                   (domyślnie EDUVISION_LIVE_KEEP_DAYS albo 60; 0 = nigdy)
    """

    _instance = None
    _published = set()          # addresses of pages known to be up to date

    def __init__(self, images, *, local=None, local_dir=None, port=None,
                 root=None, reset=True, report_hash=None, keep_days=None):
        self._sources = _as_list(images)
        if report_hash is not None and not _is_hash(report_hash):
            raise LiveReportError(f"invalid report_hash: {report_hash!r}")
        self.hash = report_hash or self.photo_hash(self._sources)
        self._lock = threading.RLock()
        self._store = _open_store(local, local_dir, port, root)
        self.local = isinstance(self._store, _LocalStore)
        self.report_updated = _sync_report(self._store)

        remote = self._read_index()
        self.existed = remote is not None or bool(
            self._store.list(self.hash + "/"))
        self._files, self._removed, self._revision = {}, {}, 0
        self._created = _now()
        if self.existed and reset:
            self.clear()
        else:
            if remote is not None:
                self._merge(remote)
                self._created = remote.get("created", self._created)
            self._write_index()
        LiveReport._instance = self
        # Na samym końcu: wątek w tle, init na niego nie czeka.
        self.cleaner = _Cleaner(self._store, self.hash, keep_days)
        self.cleaner.start()

    # ------------------------------------------------------ singleton

    @classmethod
    def init(cls, images, **options):
        """Tworzy (albo zastępuje) jedyną instancję i ją zwraca."""
        return cls(images, **options)

    @classmethod
    def get(cls):
        """Bieżąca instancja (po init) — do użycia w dowolnym module."""
        if cls._instance is None:
            raise LiveReportError("LiveReport.init(...) was not called")
        return cls._instance

    # ----------------------------------------------------------- hash

    @staticmethod
    def photo_hash(images):
        """Identyfikator zestawu zdjęć (nazwa folderu): 20 znaków hex.

        Każde zdjęcie ma swój klucz (image_hash); posortowane klucze
        (kolejność zdjęć nie ma znaczenia) -> SHA-256. Preview i ocena
        dostają te same adresy zdjęć, więc policzą ten sam hash — trzeba
        tylko w obu miejscach podać zdjęcia w tej samej postaci (adresy
        albo same zdjęcia).
        """
        sources = _as_list(images)
        with ThreadPoolExecutor(max_workers=min(4, len(sources))) as pool:
            keys = sorted(pool.map(LiveReport.image_hash, sources))
        text = HASH_VERSION + ":" + ",".join(keys)
        return hashlib.sha256(text.encode("ascii")).hexdigest()[:HASH_LENGTH]

    @staticmethod
    def image_hash(image):
        """Klucz jednego zdjęcia: SHA-256 (64 znaki hex).

        Zdjęcie z adresem URL — z adresu, bez pobierania (parametry podpisu
        pominięte). Bez adresu (plik, bajty, data URI, PIL, numpy) —
        z dokładnych pikseli po obrocie z EXIF: ten sam obraz zapisany
        bez strat w innym pliku da ten sam klucz, a każde inne zdjęcie,
        nawet bardzo podobne, inny.
        """
        if isinstance(image, str) and re.match(r"^https?:", image, re.I):
            return hashlib.sha256(
                ("url:" + _photo_address(image)).encode("utf-8")).hexdigest()
        img = _load_image(image)
        digest = hashlib.sha256(
            f"pixels:{img.width}x{img.height}:".encode("ascii"))
        digest.update(img.tobytes())
        return digest.hexdigest()

    # ---------------------------------------------------------- linki

    @classmethod
    def link(cls, images_or_hash, *, publish=False, local=None,
             local_dir=None, port=None, root=None):
        """Link do raportu bez tworzenia folderu (np. w preview, zanim
        ruszy analiza). Przyjmuje zdjęcia albo gotowy hash. Adresów URL
        nie pobiera, więc jest natychmiastowy.

        publish=True: first make sure the page itself is in the storage
        (uploaded when missing or outdated; in the cloud checked once per
        process), so the link opens even before the first analysis. Raises
        an exception when the storage does not work.
        """
        value = images_or_hash
        if not _is_hash(value):
            value = cls.photo_hash(value)
        store = _open_store(local, local_dir, port, root)
        page = store.url(REPORT)
        if publish and page not in cls._published:
            _sync_report(store)
            if isinstance(store, _S3Store):     # a local folder may change
                cls._published.add(page)
        return f"{page}?hash={value}"

    def report_url(self):
        """Link do report.html z hashem tego zestawu zdjęć."""
        return f"{self._store.url(REPORT)}?hash={self.hash}"

    def folder_url(self):
        """Adres folderu z hashem (z ukośnikiem na końcu)."""
        return self._store.url(self.hash + "/")

    def url(self, name):
        """Publiczny adres pliku z folderu."""
        return self._store.url(f"{self.hash}/{_clean_name(name)}")

    # ------------------------------------------------- zapis plików

    def upload(self, name, data, content_type=None):
        """Wrzuca plik do folderu z hashem i zwraca jego adres.

        name   np. "etap1/maska.png" (podfoldery dozwolone; znaki spoza
               A-Z a-z 0-9 . _ - zamieniane na _)
        data   bytes; str (tekst); dict/list/liczba (-> JSON); Path (plik
               z dysku); obraz PIL albo numpy BGR (kodowany wg rozszerzenia
               nazwy: .png/.jpg/.webp)
        Plik o tej samej nazwie jest nadpisywany.
        """
        name = self._check_name(name)
        body, ctype = _encode(name, data, content_type)
        with self._lock:
            self._put(name, body, ctype)
            self._write_index()
        return self.url(name)

    def status(self, message, progress=None, done=False, **extra):
        """Stan analizy dla strony (status.json): komunikat, postęp 0-1,
        czy koniec; dodatkowe pola — dowolne (JSON)."""
        data = {"message": str(message), "progress": progress,
                "done": bool(done), "time": _now(), **extra}
        return self.upload(STATUS, data)

    def upload_photos(self, max_side=1600, quality=85, folder="photos"):
        """Zmniejszone kopie zdjęć zestawu (JPEG) w <folder>/; zwraca
        adresy. Zdjęcia są wczytywane ponownie ze źródeł podanych w init."""
        urls, used = [], set()
        with self._lock:
            for index, source in enumerate(self._sources):
                img = _load_image(source)
                img.thumbnail((max_side, max_side), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, "JPEG", quality=quality)
                stem = _clean_name(Path(_source_name(source) or "").stem
                                   or f"photo_{index + 1:02d}",
                                   fallback=f"photo_{index + 1:02d}")
                name = f"{folder}/{stem}.jpg"
                while name in used:
                    name = f"{folder}/{stem}_{index + 1}.jpg"
                used.add(name)
                self._put(name, buf.getvalue(), "image/jpeg")
                urls.append(self.url(name))
            self._write_index()
        return urls

    # --------------------------------------------- odczyt i listowanie

    def list(self):
        """Pliki folderu (wg spisu, razem z wpisami innych procesów):
        [{"name", "size", "type", "updated", "revision", "url"}]."""
        with self._lock:
            remote = self._read_index()
            if remote is not None:
                self._merge(remote)
            files = sorted(self._files.values(), key=lambda f: f["added"])
        return [{**f, "url": self.url(f["name"])} for f in files]

    def read(self, name):
        """Zawartość pliku (bytes)."""
        data = self._store.get(f"{self.hash}/{_clean_name(name)}")
        if data is None:
            raise LiveReportError(f"no file '{name}' in {self.hash}/")
        return data

    def read_text(self, name):
        return self.read(name).decode("utf-8")

    def read_json(self, name):
        return json.loads(self.read(name))

    # ------------------------------------------------------ usuwanie

    def delete(self, name):
        """Usuwa plik; bez uprawnień do usuwania — nadpisuje go pustą
        zawartością. Zwraca "deleted" albo "emptied"."""
        name = self._check_name(name)
        with self._lock:
            result = self._remove(name)
            self._forget(name)
            self._write_index()
        return result

    def clear(self):
        """Czyści folder z hashem (wszystkie pliki, także spoza spisu).
        Zwraca {"deleted": n, "emptied": m}."""
        with self._lock:
            names = set(self._files)
            remote = self._read_index()
            if remote is not None:
                names |= {f["name"] for f in remote.get("files", [])}
                # Numer wersji tylko rośnie (także po resecie) — otwarta
                # strona rozpoznaje zmianę pliku po tym numerze.
                self._revision = max(self._revision,
                                     int(remote.get("revision", 0)))
            listed = self._store.list(self.hash + "/") or {}
            names |= {name for name, size in listed.items() if size}
            names.discard(INDEX)
            results = []
            if names:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(self._remove, sorted(names)))
            self._files, self._removed = {}, {}
            self._revision += 1
            self._created = _now()
            self._write_index(merge=False)
        return {"deleted": results.count("deleted"),
                "emptied": results.count("emptied")}

    # -------------------------------------------------- serwer lokalny

    @staticmethod
    def stop_local_server(port=None):
        """Zatrzymuje mini serwer trybu lokalnego (jeśli działa)."""
        port = port or _env_int("EDUVISION_LIVE_PORT", DEFAULT_PORT)
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/__stop__", data=b"", method="POST")
            urllib.request.urlopen(request, timeout=2).close()
            return True
        except Exception:
            return False

    # ---------------------------------------------------- wnętrze

    def _check_name(self, name):
        name = _clean_name(name)
        if name == INDEX:
            raise LiveReportError(f"'{INDEX}' is reserved for the file list")
        return name

    def _put(self, name, body, ctype):
        """Zapis pliku + wpis w spisie (bez zapisu spisu)."""
        self._store.put(f"{self.hash}/{name}", body, ctype)
        self._revision += 1
        old = self._files.get(name)
        self._files[name] = {
            "name": name, "type": ctype, "size": len(body),
            "updated": _now(), "revision": self._revision,
            "added": old["added"] if old else self._revision}
        self._removed.pop(name, None)

    def _remove(self, name):
        """Usuwa plik z magazynu (bez zmiany spisu — bezpieczne w wątkach).
        Bez uprawnień do usuwania: nadpisuje go pustą zawartością."""
        key = f"{self.hash}/{name}"
        if self._store.delete(key):
            return "deleted"
        self._store.put(key, b"", "application/octet-stream")
        return "emptied"

    def _forget(self, name):
        """Usuwa wpis ze spisu (pod self._lock); inny proces go nie wskrzesi."""
        self._revision += 1
        self._files.pop(name, None)
        self._removed[name] = self._revision

    def _read_index(self):
        data = self._store.get(f"{self.hash}/{INDEX}")
        if not data:
            return None
        try:
            index = json.loads(data)
        except ValueError:
            return None
        return index if isinstance(index, dict) else None

    def _merge(self, remote):
        """Dołącza wpisy z cudzego spisu (inny proces tej samej analizy):
        nowszy wpis wygrywa, usunięte przez nas pliki nie wracają."""
        self._revision = max(self._revision, int(remote.get("revision", 0)))
        for entry in remote.get("files", []):
            name = entry.get("name")
            if not name:
                continue
            revision = int(entry.get("revision", 0))
            mine = self._files.get(name)
            if revision <= self._removed.get(name, -1):
                continue
            if mine is None or revision > mine["revision"]:
                self._files[name] = {**entry, "revision": revision,
                                     "added": entry.get("added", revision)}

    def _write_index(self, merge=True):
        if merge:
            remote = self._read_index()
            if remote is not None:
                self._merge(remote)
        self._revision += 1
        files = sorted(self._files.values(), key=lambda f: f["added"])
        index = {"hash": self.hash, "created": self._created,
                 "updated": _now(), "revision": self._revision,
                 "photos": len(self._sources), "files": files}
        self._store.put(f"{self.hash}/{INDEX}",
                        json.dumps(index, indent=1).encode("utf-8"),
                        "application/json; charset=utf-8")


# ========================================================= sprzątacz

class _Cleaner:
    """
    Opróżnia w tle foldery zestawów nieużywane dłużej niż keep_days dni:
    każdy plik jest nadpisywany pustą zawartością (to działa także bez
    prawa do usuwania). Strony i modeli (<root>/report.html, models/) nie
    rusza — tylko foldery o nazwie będącej hashem.

    Bucketu nie wolno listować, więc skąd znać stare foldery? Każdy init
    dopisuje swój hash do dziennika dnia (<root>/_days/2026-12-12.json),
    a sprzątacz przegląda dzienniki starsze niż keep_days. Przerwany
    w połowie (koniec procesu) dokończy przy następnym zgłoszeniu: dzień
    jest odhaczany (cleaned.json) dopiero, gdy jest pusty.

    Jeden wątek-demon, pliki po kolei: analiza na niego nie czeka, koniec
    procesu go ucina, a błąd trafia tylko do logu.
    """

    _busy = threading.Lock()        # w procesie sprząta jeden wątek naraz

    def __init__(self, store, own_hash, keep_days=None):
        self.store, self.own_hash = store, own_hash
        self.keep_days = (_env_int("EDUVISION_LIVE_KEEP_DAYS", KEEP_DAYS)
                          if keep_days is None else int(keep_days))
        self.emptied = 0            # opróżnione foldery
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="live-report-cleaner")

    def start(self):
        self._thread.start()

    def join(self, timeout=None):
        """Czeka na koniec sprzątania (testy, skrypty)."""
        self._thread.join(timeout)

    def _run(self):
        try:
            self._note(self.own_hash, _today())
            if self.keep_days > 0 and self._busy.acquire(blocking=False):
                try:
                    self._clean()
                finally:
                    self._busy.release()
        except Exception as exc:
            self.error = exc
            _log(f"cleaner stopped: {exc!r}")
        if self.emptied:
            _log(f"cleaner: emptied {self.emptied} folder(s) not used for "
                 f"over {self.keep_days} days")

    def _note(self, own_hash, day):
        """Dopisuje hash do dziennika dnia (równoległe zapisy nie giną)."""
        def add(body):
            sets = _json_or(body, {}).get("sets", [])
            if own_hash in sets:
                return None
            return json.dumps({"sets": sets + [own_hash]}).encode("ascii")

        self.store.update(f"{DAYS}/{day}.json", add)

    def _clean(self):
        limit = _today() - timedelta(days=self.keep_days)
        done = _json_or(self.store.get(DAYS_DONE), {}).get("until")
        day = (date.fromisoformat(done) + timedelta(days=1) if done
               else DAYS_START)
        while day < limit:
            journal = f"{DAYS}/{day}.json"
            sets = _json_or(self.store.get(journal), {}).get("sets", [])
            for name in sets:
                if _is_hash(name) and name != self.own_hash:
                    self._empty(name, limit)
            if sets:
                self.store.put(journal, b"", "application/json")
            self.store.put(DAYS_DONE, json.dumps(
                {"until": day.isoformat()}).encode("ascii"),
                "application/json")
            day += timedelta(days=1)

    def _empty(self, name, limit):
        """Nadpisuje pliki folderu pustą zawartością. Spis (index.json) na
        końcu: przerwane sprzątanie wie, co zostało."""
        index = _json_or(self.store.get(f"{name}/{INDEX}"), {})
        used = _day_of(index.get("updated"))
        if used is not None and used >= limit:
            self._note(name, used)      # użyty ponownie — przyjdzie jego dzień
            return
        files = {entry["name"] for entry in index.get("files", [])
                 if entry.get("name")}
        listed = self.store.list(f"{name}/") or {}
        files |= {file for file, size in listed.items() if size}
        if not index and not files:
            return                      # już opróżniony
        for file in sorted(files - {INDEX}) + [INDEX]:
            self.store.put(f"{name}/{file}", b"", _OCTET)
        self.emptied += 1


# ===================================================== magazyn: S3

class _S3Store:
    """Bucket S3 z S3_BUCKET_URI (ten sam co obrazy feedbacku):
    podpisane żądania SigV4 jak w lf_toolkit; uprawnienia do usuwania
    i listowania wykrywane przy pierwszej próbie."""

    def __init__(self, root):
        base = os.environ.get("S3_BUCKET_URI", "").strip()
        if not base:
            raise LiveReportError(
                "S3_BUCKET_URI is not set (cloud storage). Use local=True or "
                "EDUVISION_LIVE_LOCAL=1 to work on your own computer.")
        root = "/".join(p for p in str(root).split("/") if p)
        self.base = base.rstrip("/") + (f"/{root}" if root else "")
        self.endpoint, self.key_prefix = _split_bucket_uri(self.base)
        self.region = _s3_region(self.endpoint)
        self.can_delete = None
        self.can_list = None
        self._credentials = None

    def url(self, key):
        return f"{self.base}/{key}"

    def put(self, key, body, ctype):
        reply = self._put(key, body, ctype)
        if reply.status_code != 200:
            raise LiveReportError(
                f"upload of {key} failed: HTTP {reply.status_code} "
                f"{reply.text[:300]}")

    def _put(self, key, body, ctype, **conditions):
        return self._send("PUT", self.url(key), body, {
            "Content-Type": ctype, "Cache-Control": NO_CACHE, **conditions})

    def update(self, key, change):
        """Odczyt, change(bajty albo None) -> nowe bajty (None = bez zmian)
        i zapis warunkowy: gdy inna instancja zapisała plik w międzyczasie
        (409/412), całość od nowa — żadna zmiana nie ginie. Magazyn bez
        zapisów warunkowych: zwykły zapis."""
        for attempt in range(20):
            old, etag = self._fetch(key)
            body = change(old)
            if body is None:
                return
            reply = self._put(key, body, "application/json",
                              **({"If-Match": etag} if etag
                                 else {"If-None-Match": "*"}))
            if reply.status_code == 200:
                return
            if reply.status_code not in (404, 409, 412):
                return self.put(key, body, "application/json")
            time.sleep(random.uniform(0.02, 0.1) * (attempt + 1))
        raise LiveReportError(f"update of {key} failed: too many conflicts")

    def get(self, key):
        """Bajty albo None (brak pliku)."""
        return self._fetch(key)[0]

    def _fetch(self, key):
        """(bajty, ETag) albo (None, None) — brak pliku; S3 bez prawa
        listowania zgłasza brak jako 403. Gdy podpisane żądanie nie
        przejdzie — publiczny odczyt."""
        url = self.url(key)
        reply = self._send("GET", url)
        if reply.status_code == 403:
            reply = _session().get(url, timeout=TIMEOUT_S,
                                   headers={"Cache-Control": "no-cache"})
        if reply.status_code == 200:
            return reply.content, reply.headers.get("ETag")
        if reply.status_code in (403, 404):
            return None, None
        raise LiveReportError(f"reading {key} failed: HTTP "
                              f"{reply.status_code} {reply.text[:300]}")

    def delete(self, key):
        """True — usunięty; False — brak uprawnień (403)."""
        if self.can_delete is False:
            return False
        reply = self._send("DELETE", self.url(key))
        if reply.status_code in (200, 204):
            self.can_delete = True
            return True
        if reply.status_code == 403:
            self.can_delete = False
            return False
        raise LiveReportError(f"deleting {key} failed: HTTP "
                              f"{reply.status_code} {reply.text[:300]}")

    def list(self, prefix):
        """{nazwa względem prefix: rozmiar} albo None (brak uprawnień)."""
        if self.can_list is False:
            return None
        files, token = {}, None
        full = self.key_prefix + prefix
        while True:
            query = {"list-type": "2", "prefix": full}
            if token:
                query["continuation-token"] = token
            url = self.endpoint + "/?" + "&".join(
                f"{_quote(k)}={_quote(v)}" for k, v in sorted(query.items()))
            reply = self._send("GET", url)
            if reply.status_code in (401, 403):
                self.can_list = False
                return None
            if reply.status_code != 200:
                raise LiveReportError(f"listing {prefix} failed: HTTP "
                                      f"{reply.status_code}")
            self.can_list = True
            tree = ET.fromstring(reply.content)
            for item in tree.iter():
                if item.tag.endswith("Contents"):
                    key = _xml_text(item, "Key")
                    if key.startswith(full) and key != full:
                        files[key[len(full):]] = int(_xml_text(item, "Size")
                                                     or 0)
            if _xml_text(tree, "IsTruncated") != "true":
                return files
            token = _xml_text(tree, "NextContinuationToken")

    def _send(self, method, url, body=b"", headers=None):
        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest
        headers = dict(headers or {})
        headers["x-amz-content-sha256"] = hashlib.sha256(body).hexdigest()
        request = AWSRequest(method=method, url=url, data=body,
                             headers=headers)
        SigV4Auth(self._creds(), "s3", self.region).add_auth(request)
        prepared = request.prepare()
        for attempt in range(2):
            try:
                reply = _session().request(
                    prepared.method, prepared.url, data=prepared.body,
                    headers=prepared.headers, timeout=TIMEOUT_S)
            except Exception as exc:
                if attempt:
                    raise LiveReportError(f"{method} {url}: {exc}") from exc
                continue
            if reply.status_code < 500 or attempt:
                return reply

    def _creds(self):
        if self._credentials is None:
            try:
                import botocore.session
                found = botocore.session.get_session().get_credentials()
            except Exception:
                found = None
            if found is None:
                raise LiveReportError(
                    "no AWS credentials (AWS_ACCESS_KEY_ID / "
                    "AWS_SECRET_ACCESS_KEY). On your own computer use "
                    "local=True or EDUVISION_LIVE_LOCAL=1.")
            self._credentials = found.get_frozen_credentials()
        return self._credentials


# ============================================ magazyn: tryb lokalny

class _LocalStore:
    """Folder na dysku + mini serwer HTTP (osobny proces w tle), z którego
    report.html czyta pliki. Serwer działa też po zakończeniu programu
    (aż do DEFAULT_IDLE_S bez żądań), więc link działa dalej."""

    _update_lock = threading.Lock()

    def __init__(self, folder, port):
        self.dir = Path(folder).resolve()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.port = _ensure_server(self.dir, port)

    def url(self, key):
        return f"http://127.0.0.1:{self.port}/{key}"

    def _path(self, key):
        path = (self.dir / key).resolve()
        if path != self.dir and self.dir not in path.parents:
            raise LiveReportError(f"path outside the folder: {key}")
        return path

    def put(self, key, body, ctype):
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Zapis atomowy: strona nigdy nie trafi na pół zapisany plik.
        tmp = path.with_name(f".tmp-{uuid.uuid4().hex}")
        tmp.write_bytes(body)
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:   # Windows: plik akurat czytany
                time.sleep(0.05)
        tmp.unlink(missing_ok=True)
        raise LiveReportError(f"cannot write {path}")

    def update(self, key, change):
        """Jak _S3Store.update (w obrębie jednego procesu)."""
        with self._update_lock:
            body = change(self.get(key))
            if body is not None:
                self.put(key, body, "application/json")

    def get(self, key):
        path = self._path(key)
        return path.read_bytes() if path.is_file() else None

    def delete(self, key):
        self._path(key).unlink(missing_ok=True)
        return True

    def list(self, prefix):
        return {name: size for name, size, _ in
                _walk(self._path(prefix) if prefix else self.dir)}


# ===================================================== mini serwer

class _Handler(SimpleHTTPRequestHandler):
    """Pliki z folderu + /__list__ (zawartość folderu z hashem),
    /__live__ (rozpoznanie serwera), POST /__stop__. Bez cache."""

    def end_headers(self):
        self.send_header("Cache-Control", NO_CACHE)
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_GET(self):
        self.server.last_request = time.time()
        url = urllib.parse.urlsplit(self.path)
        if url.path == "/__live__":
            return self._json({"app": SERVER_APP,
                               "dir": str(self.server.folder)})
        if url.path == "/__list__":
            prefix = urllib.parse.parse_qs(url.query).get("prefix", [""])[0]
            folder = (self.server.folder / prefix).resolve()
            if folder != self.server.folder and \
                    self.server.folder not in folder.parents:
                return self.send_error(400, "bad prefix")
            files = [{"name": name, "size": size, "revision": mtime_ns,
                      "type": _guess_type(name),
                      "updated": _iso(mtime_ns / 1e9)}
                     for name, size, mtime_ns in _walk(folder)
                     if name != INDEX]
            return self._json({"files": files})
        return super().do_GET()

    def do_POST(self):
        if urllib.parse.urlsplit(self.path).path != "/__stop__":
            return self.send_error(404)
        self._json({"stopped": True})
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def _json(self, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    # Windows: SO_REUSEADDR pozwala dwóm serwerom zająć ten sam port.
    allow_reuse_address = os.name != "nt"


def serve(folder, port=DEFAULT_PORT, idle=DEFAULT_IDLE_S):
    """Mini serwer trybu lokalnego (na pierwszym planie). Kończy się po
    `idle` sekundach bez żądań (0 = nigdy) albo po POST /__stop__."""
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    server = _Server(("127.0.0.1", port),
                     partial(_Handler, directory=str(folder)))
    server.folder = folder
    server.last_request = time.time()

    def watch():
        while idle:
            time.sleep(min(10, idle))
            if time.time() - server.last_request > idle:
                server.shutdown()
                return

    threading.Thread(target=watch, daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()


def _probe(port):
    """Opis naszego serwera na porcie albo None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/__live__",
                                    timeout=1) as reply:
            info = json.loads(reply.read())
        return info if info.get("app") == SERVER_APP else None
    except Exception:
        return None


def _port_busy(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _ensure_server(folder, port):
    """Port działającego serwera dla folderu; w razie potrzeby uruchamia
    go jako osobny proces w tle (zajęty port -> następny)."""
    for candidate in range(port, port + 10):
        info = _probe(candidate)
        if info is not None:
            if Path(info.get("dir", "")).resolve() == folder:
                return candidate
            continue                  # nasz serwer, ale inny folder
        if _port_busy(candidate):
            continue                  # port zajęty przez inny program
        command = [sys.executable, str(Path(__file__).resolve()), "serve",
                   "--dir", str(folder), "--port", str(candidate), "--idle",
                   str(_env_int("EDUVISION_LIVE_IDLE_S", DEFAULT_IDLE_S))]
        _spawn_detached(command)
        deadline = time.time() + 15
        while time.time() < deadline:
            info = _probe(candidate)
            if info is not None:
                if Path(info.get("dir", "")).resolve() == folder:
                    return candidate
                break                 # ktoś nas uprzedził innym folderem
            time.sleep(0.1)
    raise LiveReportError(f"cannot start the local server (ports "
                          f"{port}-{port + 9})")


def _spawn_detached(command):
    """Proces niezależny od naszego (przeżyje koniec programu)."""
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
               "stderr": subprocess.DEVNULL, "close_fds": True}
    if os.name != "nt":
        subprocess.Popen(command, start_new_session=True, **options)
        return
    flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    try:
        # Terminal / IDE może zamykać wszystkie procesy potomne (job
        # object) — wtedy wychodzimy z niego, o ile pozwala.
        subprocess.Popen(command, creationflags=flags
                         | subprocess.CREATE_BREAKAWAY_FROM_JOB, **options)
    except OSError:
        subprocess.Popen(command, creationflags=flags, **options)


# ====================================================== pomocnicze

def _open_store(local, local_dir, port, root):
    if local is None:
        local = os.environ.get("EDUVISION_LIVE_LOCAL", "") == "1"
    if local:
        folder = (local_dir or os.environ.get("EDUVISION_LIVE_DIR")
                  or Path(tempfile.gettempdir()) / "eduvision-live")
        return _LocalStore(folder, port or _env_int("EDUVISION_LIVE_PORT",
                                                    DEFAULT_PORT))
    return _S3Store(root if root is not None else os.environ.get(
        "EDUVISION_LIVE_ROOT", DEFAULT_ROOT))


def _sync_report(store):
    """Wrzuca stronę (report.html + models/*.stl) do <root>/, gdy jej
    brak albo jest inna. Porównanie po skrótach z <root>/static.json —
    bez pobierania samych plików przy każdym zgłoszeniu."""
    if not REPORT_FILE.is_file():
        raise LiveReportError(f"missing {REPORT_FILE}")
    files = {p.relative_to(REPORT_DIR).as_posix(): p
             for pattern in STATIC_PATTERNS
             for p in sorted(REPORT_DIR.glob(pattern)) if p.is_file()}
    local = {name: hashlib.sha256(path.read_bytes()).hexdigest()
             for name, path in files.items()}
    try:
        remote = json.loads(store.get(STATIC_MANIFEST) or b"{}")
    except ValueError:
        remote = {}
    changed = [name for name in local if remote.get(name) != local[name]]
    for name in changed:
        ctype = ("text/html; charset=utf-8" if name.endswith(".html")
                 else _guess_type(name))
        store.put(name, files[name].read_bytes(), ctype)
    if changed or remote != local:
        store.put(STATIC_MANIFEST, json.dumps(local).encode(),
                  "application/json")
    return bool(changed)


def _as_list(images):
    """Wejście -> lista źródeł zdjęć (folder = wszystkie zdjęcia w nim)."""
    if images is None:
        items = []
    elif isinstance(images, (list, tuple)) and not _is_pair(images):
        items = list(images)
    else:
        items = [images]
    sources = []
    for item in items:
        if isinstance(item, (str, Path)) and not _is_inline(item) and \
                Path(item).is_dir():
            sources += sorted(p for p in Path(item).iterdir()
                              if p.suffix.lower() in IMAGE_EXTENSIONS)
        else:
            sources.append(item)
    if not sources:
        raise LiveReportError("no photos given")
    return sources


def _is_pair(value):
    return (isinstance(value, tuple) and len(value) == 2
            and isinstance(value[0], str)
            and isinstance(value[1], (bytes, bytearray)))


def _is_inline(value):
    return isinstance(value, str) and re.match(r"^(https?|data):", value,
                                               re.I) is not None


def _source_name(source):
    if _is_pair(source):
        return source[0]
    if isinstance(source, Path):
        return source.name
    if isinstance(source, str):
        if source.lower().startswith("data:"):
            return None
        return Path(urllib.parse.unquote(
            urllib.parse.urlsplit(source).path)).name
    return None


def _read_bytes(source):
    if _is_pair(source):
        return bytes(source[1])
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, str) and source.lower().startswith("data:"):
        header, _, payload = source.partition(",")
        if ";base64" in header:
            return base64.b64decode(payload)
        return urllib.parse.unquote_to_bytes(payload)
    if isinstance(source, str) and re.match(r"^https?:", source, re.I):
        reply = _session().get(source, timeout=TIMEOUT_S)
        if reply.status_code != 200:
            raise LiveReportError(f"cannot download {source}: HTTP "
                                  f"{reply.status_code}")
        return reply.content
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise LiveReportError(f"no such photo: {source}")
        return path.read_bytes()
    raise LiveReportError(f"unsupported photo: {type(source).__name__}")


def _load_image(source):
    """Dowolne źródło -> obraz PIL RGB (obrót z EXIF, przezroczystość na
    białym tle)."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, np.ndarray):
        img = _from_array(source)
    else:
        try:
            import pillow_heif         # HEIC z iPhone'a, gdy dostępne
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        try:
            img = Image.open(io.BytesIO(_read_bytes(source)))
            img.load()
        except LiveReportError:
            raise
        except Exception as exc:
            label = _source_name(source) or type(source).__name__
            raise LiveReportError(f"not an image: {label} ({exc})") from exc
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and
                                            "transparency" in img.info):
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(
            Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
    return img.convert("RGB")


def _from_array(array):
    """numpy (OpenCV: BGR / BGRA / szary) -> PIL."""
    array = np.asarray(array)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    if array.ndim == 3 and array.shape[2] == 3:
        return Image.fromarray(array[:, :, ::-1].copy())
    if array.ndim == 3 and array.shape[2] == 4:
        return Image.fromarray(array[:, :, [2, 1, 0, 3]].copy(), "RGBA")
    return Image.fromarray(array.squeeze())


def _is_hash(value):
    return isinstance(value, str) and re.fullmatch(
        r"[0-9a-f]{%d}" % HASH_LENGTH, value) is not None


def _photo_address(url):
    """Adres zdjęcia bez tego, co nie wskazuje pliku: protokołu, kotwicy
    i parametrów podpisu. Pozostałe parametry zostają (np. ?id=... też
    rozróżnia pliki)."""
    parts = urllib.parse.urlsplit(url.strip())
    query = sorted((name, value) for name, value in urllib.parse.parse_qsl(
        parts.query, keep_blank_values=True)
        if not SIGNATURE_PARAMS.match(name))
    return json.dumps([parts.netloc.lower(),
                       urllib.parse.unquote(parts.path), query])


def _json_or(data, default):
    """Słownik JSON z bajtów; pusty, brakujący albo uszkodzony -> default."""
    try:
        value = json.loads(data) if data else None
    except ValueError:
        value = None
    return value if isinstance(value, dict) else default


def _today():
    return datetime.now(timezone.utc).date()


def _day_of(text):
    """Data z zapisu _iso() albo None."""
    try:
        return date.fromisoformat(str(text)[:10])
    except ValueError:
        return None


def _log(text):
    print(f"[eduvision] live report: {text}", file=sys.stderr, flush=True)


def _encode(name, data, content_type):
    """Dane do wysłania -> (bajty, Content-Type)."""
    guessed = _guess_type(name)
    if isinstance(data, (bytes, bytearray, memoryview)):
        body, kind = bytes(data), None
    elif isinstance(data, Path):
        body, kind = data.read_bytes(), _guess_type(data.name)
    elif isinstance(data, (Image.Image, np.ndarray)):
        img = data if isinstance(data, Image.Image) else _from_array(data)
        fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP",
               ".bmp": "BMP"}.get(Path(name).suffix.lower(), "PNG")
        if fmt in ("JPEG", "BMP"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, fmt, **({"quality": 90} if fmt != "BMP" else {}))
        body, kind = buf.getvalue(), Image.MIME[fmt]
    elif isinstance(data, str):
        body, kind = data.encode("utf-8"), "text/plain"
    else:
        body = json.dumps(data, ensure_ascii=False, indent=1,
                          default=str).encode("utf-8")
        kind = "application/json"
    ctype = content_type or (guessed if guessed != _OCTET else None) \
        or kind or _OCTET
    if (ctype.startswith("text/") or ctype == "application/json") and \
            "charset" not in ctype:
        ctype += "; charset=utf-8"
    return body, ctype


_OCTET = "application/octet-stream"


def _guess_type(name):
    ext = Path(name).suffix.lower()
    known = {".json": "application/json", ".md": "text/markdown",
             ".csv": "text/csv", ".txt": "text/plain", ".log": "text/plain",
             ".yaml": "text/yaml", ".yml": "text/yaml",
             ".html": "text/html", ".svg": "image/svg+xml",
             ".webp": "image/webp", ".glb": "model/gltf-binary",
             ".ply": "application/octet-stream"}
    return known.get(ext) or mimetypes.guess_type(name)[0] or _OCTET


def _clean_name(name, fallback=None):
    parts = [re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip(".")
             for part in str(name).replace("\\", "/").split("/")]
    parts = [part for part in parts if part]
    if not parts:
        if fallback:
            return fallback
        raise LiveReportError(f"invalid file name: {name!r}")
    return "/".join(parts)


def _walk(folder):
    """(nazwa względna, rozmiar, mtime_ns) plików pod folderem."""
    if not folder.is_dir():
        return []
    found = []
    for path in folder.rglob("*"):
        if path.is_file() and not path.name.startswith(".tmp-"):
            stat = path.stat()
            found.append((path.relative_to(folder).as_posix(), stat.st_size,
                          stat.st_mtime_ns))
    return sorted(found, key=lambda item: item[2])


def _split_bucket_uri(url):
    """Adres folderu w buckecie -> (adres bucketu, prefiks kluczy)."""
    parts = urllib.parse.urlsplit(url)
    path = [p for p in parts.path.split("/") if p]
    host = parts.netloc.lower()
    origin = f"{parts.scheme}://{parts.netloc}"
    # bucket.s3.eu-west-2.amazonaws.com (nazwa bucketu w adresie hosta;
    # także z kropkami) albo s3.eu-west-2.amazonaws.com/bucket (w ścieżce;
    # tak też MinIO i inne serwery zgodne z S3).
    virtual = (host.endswith("amazonaws.com") and ".s3" in host
               and not host.startswith(("s3.", "s3-")))
    if not virtual and path:
        origin, path = f"{origin}/{path[0]}", path[1:]
    return origin, "/".join(path) + "/" if path else ""


def _s3_region(endpoint):
    match = re.search(r"s3[.-]([a-z0-9-]+)\.amazonaws\.com", endpoint)
    if match and match.group(1) not in ("external-1", "accelerate"):
        return match.group(1)
    return (os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
            or "eu-west-2")


def _xml_text(node, name):
    for child in node:
        if child.tag.endswith("}" + name) or child.tag == name:
            return child.text or ""
    return ""


def _quote(text):
    return urllib.parse.quote(str(text), safe="-_.~")


_http_local = threading.local()


def _session():
    import requests
    if not hasattr(_http_local, "session"):
        _http_local.session = requests.Session()
    return _http_local.session


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _now():
    return _iso(time.time())


def _iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")


# ===================================================== wiersz poleceń

def _main(argv=None):
    parser = argparse.ArgumentParser(
        prog="live_report.py",
        description="LiveReport: hash zdjęć, przykład, mini serwer.")
    commands = parser.add_subparsers(dest="command", required=True)

    cmd = commands.add_parser("hash", help="hash zestawu zdjęć")
    cmd.add_argument("photos", nargs="+")
    cmd.add_argument("--each", action="store_true",
                     help="osobny klucz każdego zdjęcia")

    cmd = commands.add_parser("demo", help="przykładowy raport z plikami")
    cmd.add_argument("photos", nargs="+")
    cmd.add_argument("--local", action="store_true",
                     help="folder na dysku + mini serwer zamiast chmury")
    cmd.add_argument("--dir", help="folder trybu lokalnego")

    cmd = commands.add_parser("serve", help="mini serwer trybu lokalnego")
    cmd.add_argument("--dir", default=str(Path(tempfile.gettempdir())
                                          / "eduvision-live"))
    cmd.add_argument("--port", type=int, default=DEFAULT_PORT)
    cmd.add_argument("--idle", type=int, default=0,
                     help="koniec po tylu sekundach bez żądań (0 = nigdy)")

    cmd = commands.add_parser("stop", help="zatrzymaj mini serwer")
    cmd.add_argument("--port", type=int, default=DEFAULT_PORT)

    args = parser.parse_args(argv)
    if args.command == "hash":
        if args.each:
            for photo in args.photos:
                print(LiveReport.image_hash(photo), photo)
        else:
            print(LiveReport.photo_hash(args.photos))
    elif args.command == "demo":
        live = LiveReport.init(args.photos, local=args.local or None,
                               local_dir=args.dir)
        live.status("Preparing the example…", progress=0.1)
        live.upload_photos()
        live.upload("notes.txt", "Plain text file from LiveReport.upload().")
        live.upload("stage_1/result.json", {
            "stage": "stage_1", "parts_found": 3, "ok": True})
        live.status("Example ready", progress=1.0, done=True)
        print(live.report_url())
    elif args.command == "serve":
        print(f"http://127.0.0.1:{args.port}/  ({args.dir})", flush=True)
        serve(args.dir, args.port, args.idle)
    elif args.command == "stop":
        print("stopped" if LiveReport.stop_local_server(args.port)
              else "no server")


if __name__ == "__main__":
    _main()
