import base64
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_report  # noqa: E402
from live_report import LiveReport, LiveReportError  # noqa: E402

TEST_PORT = 18765


def photo(seed, size=(1600, 1200)):
    """Sztuczne 'zdjęcie': gładkie plamy + gradient (jak scena, nie szum)."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    img = Image.fromarray(coarse).resize(size, Image.BICUBIC)
    ramp = np.linspace(0, 60, size[0])[None, :, None]
    return Image.fromarray(np.clip(np.asarray(img) + ramp, 0, 255)
                           .astype(np.uint8))


def encode(img, fmt="JPEG", **options):
    buf = io.BytesIO()
    img.save(buf, fmt, **options)
    return buf.getvalue()


def on_day(day):
    """Zegar LiveReport ustawiony na podany dzień ("2027-01-05")."""
    return mock.patch.multiple(
        live_report, _now=lambda: f"{day}T10:00:00.000Z",
        _today=lambda: date.fromisoformat(day))


class TestPhotoHash(unittest.TestCase):

    def test_url_is_hashed_without_download(self):
        bucket = "https://bucket.s3.eu-west-2.amazonaws.com/img"
        with mock.patch.object(live_report, "_session",
                               side_effect=AssertionError("download")):
            plain = LiveReport.photo_hash([f"{bucket}/a.jpg",
                                           f"{bucket}/b.jpg"])
            # Ten sam plik podpisany dwa razy (preview i ocena).
            signed = [LiveReport.photo_hash([
                f"{bucket}/{name}.jpg?X-Amz-Date={n}&X-Amz-Signature=f{n}"
                for name in "ab"]) for n in (1, 2)]
            self.assertEqual({plain, *signed}, {plain})
            self.assertRegex(plain, r"^[0-9a-f]{20}$")
            # Inny upload = inny adres, choćby zdjęcie było identyczne.
            self.assertNotEqual(plain, LiveReport.photo_hash(
                [f"{bucket}/a.jpg", f"{bucket}/c.jpg"]))
            # Zwykłe parametry też rozróżniają pliki.
            self.assertNotEqual(LiveReport.photo_hash("https://x.org/f?id=1"),
                                LiveReport.photo_hash("https://x.org/f?id=2"))

    def test_very_similar_photos_differ(self):
        # Ten sam przedmiot: ujęcie przesunięte o 1 piksel, trochę jaśniejsze
        # i z jednym innym pikselem.
        base = np.asarray(photo(1))
        other = base.copy()
        other[0, 0, 0] ^= 1
        shots = [base, np.roll(base, 1, axis=1),
                 np.clip(base.astype(int) + 1, 0, 255).astype(np.uint8),
                 other]
        hashes = {LiveReport.photo_hash(encode(Image.fromarray(shot), "PNG"))
                  for shot in shots}
        self.assertEqual(len(hashes), len(shots))

    def test_order_of_photos_does_not_matter(self):
        a, b = encode(photo(1)), encode(photo(2))
        self.assertEqual(LiveReport.photo_hash([a, b]),
                         LiveReport.photo_hash([b, a]))

    def test_different_photos_differ(self):
        a, b = encode(photo(1)), encode(photo(2))
        self.assertNotEqual(LiveReport.photo_hash(a), LiveReport.photo_hash(b))
        self.assertNotEqual(LiveReport.photo_hash([a]),
                            LiveReport.photo_hash([a, b]))

    def test_all_input_kinds_give_same_hash(self):
        img = photo(3)
        data = encode(img, "PNG")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "IMG_1.png"
            path.write_bytes(data)
            sources = [data, ("IMG_1.png", data), str(path), path, img,
                       np.asarray(img)[:, :, ::-1],          # OpenCV: BGR
                       "data:image/png;base64,"
                       + base64.b64encode(data).decode()]
            hashes = {LiveReport.image_hash(s) for s in sources}
            self.assertEqual(len(hashes), 1)
            # Folder = wszystkie zdjęcia w nim.
            self.assertEqual(LiveReport.photo_hash(folder),
                             LiveReport.photo_hash(data))

    def test_exif_orientation(self):
        # Telefon zapisuje piksele obrócone + znacznik "obróć o 90° w prawo";
        # ta sama scena zapisana już obrócona ma mieć ten sam hash.
        img = photo(4)
        exif = Image.Exif()
        exif[0x0112] = 6
        stored = img.transpose(Image.Transpose.ROTATE_90)
        with_tag = encode(stored, "PNG", exif=exif)
        self.assertEqual(LiveReport.image_hash(with_tag),
                         LiveReport.image_hash(encode(img, "PNG")))
        self.assertNotEqual(LiveReport.image_hash(encode(stored, "PNG")),
                            LiveReport.image_hash(encode(img, "PNG")))

    def test_bad_input(self):
        with self.assertRaises(LiveReportError):
            LiveReport.photo_hash([])
        with self.assertRaises(LiveReportError):
            LiveReport.photo_hash(b"not an image")
        with self.assertRaises(LiveReportError):
            LiveReport.init(b"x", report_hash="../report.html", local=True)


class TestLocalMode(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {"EDUVISION_LIVE_IDLE_S": "120"})
        self.env.start()
        self.photos = [encode(photo(10)), encode(photo(11))]
        self.port = TEST_PORT

    def tearDown(self):
        LiveReport.stop_local_server(self.port)
        self.env.stop()

    def init(self, **options):
        live = LiveReport.init(self.photos, local=True, local_dir=self.folder,
                               port=TEST_PORT, **options)
        self.port = live._store.port
        return live

    def get(self, url):
        with urllib.request.urlopen(url, timeout=5) as reply:
            return reply.read(), reply.headers

    def test_folder_upload_list_read_delete(self):
        live = self.init()
        self.assertIs(LiveReport.get(), live)
        self.assertFalse(live.existed)
        self.assertTrue((Path(self.folder) / "report.html").is_file())
        self.assertTrue((Path(self.folder) / live.hash / "index.json")
                        .is_file())

        live.upload("stage_1/result.json", {"ok": True})
        live.upload("notes.txt", "hello")
        live.upload("raw.bin", b"\x00\x01")
        live.upload("view.png", photo(12, (64, 48)))
        live.status("Stage 1", progress=0.5)
        names = [f["name"] for f in live.list()]
        self.assertEqual(names, ["stage_1/result.json", "notes.txt",
                                 "raw.bin", "view.png", "status.json"])
        self.assertEqual(live.read_json("stage_1/result.json"), {"ok": True})
        self.assertEqual(live.read_text("notes.txt"), "hello")
        self.assertEqual(live.read("raw.bin"), b"\x00\x01")

        self.assertEqual(live.delete("notes.txt"), "deleted")
        self.assertNotIn("notes.txt", [f["name"] for f in live.list()])
        with self.assertRaises(LiveReportError):
            live.read("notes.txt")
        with self.assertRaises(LiveReportError):
            live.upload("index.json", {})

        # Ten sam zestaw drugi raz: folder istniał -> wyczyszczony.
        again = self.init()
        self.assertEqual(again.hash, live.hash)
        self.assertTrue(again.existed)
        self.assertEqual(again.list(), [])
        self.assertFalse(again.report_updated)

    def test_attach_without_reset(self):
        first = self.init()
        first.upload("a.txt", "A")
        second = self.init(reset=False)
        second.upload("b.txt", "B")
        # Obie instancje widzą oba pliki (wspólny spis).
        self.assertEqual({f["name"] for f in first.list()}, {"a.txt", "b.txt"})

    def test_server_and_links(self):
        live = self.init()
        live.upload("x/y.json", [1, 2])
        url = live.report_url()
        self.assertEqual(url, f"http://127.0.0.1:{self.port}/report.html"
                              f"?hash={live.hash}")
        self.assertEqual(LiveReport.link(self.photos, local=True,
                                         local_dir=self.folder,
                                         port=TEST_PORT), url)
        body, headers = self.get(url)
        self.assertIn(b"GearBox analysis", body)     # strona z report/
        self.assertIn("no-store", headers["Cache-Control"])
        # Modele części do widoku 3D obok strony.
        body, _ = self.get(url.split("report.html")[0]
                           + "models/engine.stl")
        self.assertGreater(len(body), 1000)
        body, _ = self.get(live.url("x/y.json"))
        self.assertEqual(json.loads(body), [1, 2])
        body, _ = self.get(f"http://127.0.0.1:{self.port}/__list__?prefix="
                           f"{live.hash}/")
        self.assertEqual([f["name"] for f in json.loads(body)["files"]],
                         ["x/y.json"])

    def test_hash_counted_earlier_from_urls(self):
        # Ocena: hash z adresów, a do init trafiają już tylko bajty.
        urls = ["https://x.org/a.jpg", "https://x.org/b.jpg"]
        live = self.init(report_hash=LiveReport.photo_hash(urls))
        self.assertEqual(LiveReport.link(urls, local=True, port=self.port,
                                         local_dir=self.folder),
                         live.report_url())

    def sizes(self, live):
        folder = Path(self.folder) / live.hash
        return {p.relative_to(folder).as_posix(): p.stat().st_size
                for p in folder.rglob("*") if p.is_file()}

    def submit(self, name, day, **options):
        """Zgłoszenie ucznia danego dnia (z czekaniem na sprzątacza)."""
        with on_day(day):
            live = self.init(report_hash=LiveReport.photo_hash(
                f"https://x.org/{name}.jpg"), **options)
            live.upload("state.json", {"student": name})
            live.upload("img/photo.jpg", b"photo of " + name.encode())
            live.cleaner.join(30)
        self.assertIsNone(live.cleaner.error)
        return live

    def test_cleaner_empties_only_old_folders(self):
        old = self.submit("old", "2027-01-05")
        recent = self.submit("recent", "2027-02-20")
        before = self.sizes(recent)
        current = self.submit("current", "2027-03-10")   # granica: 9 stycznia

        self.assertEqual(current.cleaner.emptied, 1)
        self.assertEqual(self.sizes(old), {"state.json": 0, "img/photo.jpg": 0,
                                           "index.json": 0})
        self.assertEqual(self.sizes(recent), before)
        self.assertTrue(all(self.sizes(current).values()))
        # Strona i modele zostają.
        for name in ("report.html", "models/engine.stl", "static.json"):
            self.assertGreater((Path(self.folder) / name).stat().st_size, 0)
        # Następne zgłoszenie tego dnia nie sprząta drugi raz.
        self.assertEqual(self.submit("next", "2027-03-10").cleaner.emptied, 0)

    def test_cleaner_counts_from_last_use(self):
        first = self.submit("same", "2027-01-05")
        self.submit("same", "2027-02-20")                # wysłane ponownie
        self.submit("other", "2027-03-10")
        self.assertTrue(all(self.sizes(first).values()))
        self.submit("other", "2027-04-22")               # 61 dni od 20 lutego
        self.assertFalse(any(self.sizes(first).values()))

    def test_cleaner_period_is_configurable(self):
        old = self.submit("old", "2027-01-05")
        self.submit("a", "2027-06-01", keep_days=0)      # wyłączony
        with mock.patch.dict(os.environ, {"EDUVISION_LIVE_KEEP_DAYS": "200"}):
            self.submit("b", "2027-06-01")
        self.assertTrue(all(self.sizes(old).values()))
        with mock.patch.dict(os.environ, {"EDUVISION_LIVE_KEEP_DAYS": "7"}):
            self.submit("c", "2027-01-13")
        self.assertFalse(any(self.sizes(old).values()))

    def test_interrupted_cleaning_is_finished_later(self):
        sets = [self.submit(f"s{n}", "2027-01-05") for n in range(3)]
        put, calls = live_report._LocalStore.put, []

        def failing(store, key, body, ctype):
            if not body:
                calls.append(key)
                if len(calls) > 4:
                    raise OSError("process killed")
            put(store, key, body, ctype)

        with mock.patch.object(live_report._LocalStore, "put", failing), \
                on_day("2027-03-10"), mock.patch("sys.stderr", io.StringIO()):
            live = self.init(report_hash=LiveReport.photo_hash(
                "https://x.org/new.jpg"))
            live.cleaner.join(30)
            live.upload("a.txt", "analysis goes on")
        self.assertIsInstance(live.cleaner.error, OSError)
        self.assertTrue(any(size for live in sets
                            for size in self.sizes(live).values()))
        self.submit("later", "2027-03-11")
        self.assertFalse(any(size for live in sets
                             for size in self.sizes(live).values()))

    def test_names_are_cleaned(self):
        live = self.init()
        url = live.upload("../../etap 1/wynik ąę.json", {})
        self.assertTrue(url.endswith(f"/{live.hash}/etap_1/wynik_.json"))
        self.assertTrue((Path(self.folder) / live.hash / "etap_1" /
                         "wynik_.json").is_file())


class FakeS3(BaseHTTPRequestHandler):
    """Atrapa bucketu S3 (styl ścieżki /bucket/klucz) z wyłączanymi
    uprawnieniami do usuwania i listowania."""

    objects, requests_seen = {}, []
    allow_delete = allow_list = True
    conditional = True              # zapisy warunkowe (If-Match)
    days_open = threading.Event()   # zamknięte: pliki sprzątacza wiszą
    lock = threading.Lock()

    @staticmethod
    def etag(body):
        return f'"{hashlib.md5(body).hexdigest()}"'

    def _conflict(self):
        """Kod błędu zapisu warunkowego albo None."""
        match = self.headers["If-Match"]
        if match is None and self.headers["If-None-Match"] is None:
            return None
        if not FakeS3.conditional:
            return 501
        found = FakeS3.objects.get(self._key())
        if match is None:
            return 412 if found else None
        return None if found and self.etag(found[0]) == match else 412

    def _key(self):
        path = urllib.parse.urlsplit(self.path).path
        return urllib.parse.unquote(path.split("/", 2)[2]) \
            if path.count("/") >= 2 else ""

    def _reply(self, code, body=b"", ctype="application/xml"):
        self.send_response(code)
        if self.command == "GET" and code == 200:
            self.send_header("ETag", self.etag(body))
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        body = self.rfile.read(int(self.headers["Content-Length"] or 0))
        FakeS3.requests_seen.append(("PUT", self._key(), dict(self.headers)))
        with FakeS3.lock:
            error = self._conflict()
            if error is None:
                FakeS3.objects[self._key()] = (body,
                                               self.headers["Content-Type"])
        self._reply(error or 200)

    def do_GET(self):
        if "/_days/" in self.path:
            FakeS3.days_open.wait(60)
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        if "list-type" in query:
            if not FakeS3.allow_list:
                return self._reply(403)
            prefix = query["prefix"][0]
            items = "".join(
                f"<Contents><Key>{k}</Key><Size>{len(v[0])}</Size></Contents>"
                for k, v in sorted(FakeS3.objects.items())
                if k.startswith(prefix))
            return self._reply(200, (
                '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/'
                f'2006-03-01/">{items}<IsTruncated>false</IsTruncated>'
                '</ListBucketResult>').encode())
        if self._key() not in FakeS3.objects:
            return self._reply(403)        # S3 bez prawa listowania: 403
        body, ctype = FakeS3.objects[self._key()]
        self._reply(200, body, ctype)

    def do_DELETE(self):
        FakeS3.requests_seen.append(("DELETE", self._key(), {}))
        if not FakeS3.allow_delete:
            return self._reply(403)
        FakeS3.objects.pop(self._key(), None)
        self._reply(204)

    def log_message(self, *args):
        pass


class TestS3Mode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeS3)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeS3.objects, FakeS3.requests_seen = {}, []
        FakeS3.allow_delete = FakeS3.allow_list = True
        FakeS3.conditional = True
        FakeS3.days_open.set()
        LiveReport._published.clear()
        port = self.server.server_address[1]
        self.env = mock.patch.dict(os.environ, {
            "S3_BUCKET_URI": f"http://127.0.0.1:{port}/bucket",
            "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test",
            "AWS_REGION": "eu-west-2", "EDUVISION_LIVE_LOCAL": ""})
        self.env.start()
        for name in ("AWS_SESSION_TOKEN", "AWS_PROFILE"):
            os.environ.pop(name, None)
        self.photos = encode(photo(20))

    def tearDown(self):
        self.env.stop()

    def prefix(self, live):
        return f"eduvision/gearbox-live/{live.hash}/"

    def test_upload_signed_with_no_cache_and_report(self):
        live = LiveReport.init(self.photos)
        live.cleaner.join(30)
        self.assertTrue(live.report_updated)
        body, ctype = FakeS3.objects["eduvision/gearbox-live/report.html"]
        self.assertTrue(ctype.startswith("text/html"))
        url = live.upload("r.json", {"a": 1})
        self.assertEqual(url, f"{os.environ['S3_BUCKET_URI']}/eduvision/"
                              f"gearbox-live/{live.hash}/r.json")
        method, key, headers = FakeS3.requests_seen[-2]
        self.assertEqual(key, self.prefix(live) + "r.json")
        self.assertIn("AWS4-HMAC-SHA256", headers["Authorization"])
        self.assertIn("no-store", headers["Cache-Control"])
        self.assertEqual(live.read_json("r.json"), {"a": 1})
        self.assertEqual(live.report_url(), f"{os.environ['S3_BUCKET_URI']}/"
                         f"eduvision/gearbox-live/report.html?hash={live.hash}")
        self.assertIn("eduvision/gearbox-live/models/engine.stl",
                      FakeS3.objects)
        # Raport aktualny (skróty w static.json) -> bez ponownego wysyłania
        # i bez pobierania plików strony.
        before = len(FakeS3.requests_seen)
        self.assertFalse(LiveReport.init(self.photos).report_updated)
        keys = [key for _, key, _ in FakeS3.requests_seen[before:]]
        self.assertNotIn("eduvision/gearbox-live/report.html", keys)

    def test_link_publishes_the_page_once(self):
        """Preview before the first analysis: the page is put into an empty
        bucket, no folder is created, and the next link needs no requests."""
        root = "eduvision/gearbox-live/"
        photos = ["https://example.com/a.jpg"]
        self.assertTrue(LiveReport.link(photos).startswith(
            f"{os.environ['S3_BUCKET_URI']}/{root}report.html?hash="))
        self.assertEqual(FakeS3.requests_seen, [])
        link = LiveReport.link(photos, publish=True)
        self.assertEqual(link, LiveReport.link(photos))
        self.assertIn(root + "report.html", FakeS3.objects)
        self.assertIn(root + "models/engine.stl", FakeS3.objects)
        self.assertFalse([key for key in FakeS3.objects
                          if link.split("=")[1] in key])
        before = len(FakeS3.requests_seen)
        LiveReport.link(photos, publish=True)
        self.assertEqual(len(FakeS3.requests_seen), before)

    def test_reset_deletes_everything(self):
        live = LiveReport.init(self.photos)
        live.upload("a.txt", "A")
        FakeS3.objects[self.prefix(live) + "manual.bin"] = (b"x", "x/y")
        again = LiveReport.init(self.photos)
        self.assertTrue(again.existed)
        left = [k for k in FakeS3.objects if k.startswith(self.prefix(live))]
        self.assertEqual(left, [self.prefix(live) + "index.json"])
        self.assertEqual(again.list(), [])

    def test_without_delete_and_list_permission_files_are_emptied(self):
        FakeS3.allow_delete = FakeS3.allow_list = False
        live = LiveReport.init(self.photos)
        live.upload("a.txt", "A")
        self.assertEqual(live.delete("a.txt"), "emptied")
        self.assertEqual(FakeS3.objects[self.prefix(live) + "a.txt"][0], b"")
        live.upload("b.txt", "B")
        result = LiveReport.init(self.photos)
        self.assertTrue(result.existed)
        self.assertEqual(FakeS3.objects[self.prefix(live) + "b.txt"][0], b"")
        self.assertEqual(result.list(), [])
        self.assertFalse(result._store.can_delete)
        self.assertFalse(result._store.can_list)

    def submit(self, name, day):
        with on_day(day):
            live = LiveReport.init(self.photos, report_hash=LiveReport
                                   .photo_hash(f"https://x.org/{name}.jpg"))
            live.upload("state.json", {"student": name})
            live.cleaner.join(30)
        self.assertIsNone(live.cleaner.error)
        return live

    def test_cleaner_without_delete_and_list_permission(self):
        FakeS3.allow_delete = FakeS3.allow_list = False
        old = self.submit("old", "2027-01-05")
        recent = self.submit("recent", "2027-03-01")
        FakeS3.requests_seen.clear()
        self.submit("current", "2027-03-10")
        self.assertEqual({body for key, (body, _) in FakeS3.objects.items()
                          if key.startswith(self.prefix(old))}, {b""})
        self.assertTrue(FakeS3.objects[self.prefix(recent) + "state.json"][0])
        self.assertTrue(FakeS3.objects["eduvision/gearbox-live/report.html"][0])
        # Nadpisywanie pustą zawartością, bez usuwania.
        self.assertNotIn("DELETE", {m for m, _, _ in FakeS3.requests_seen})

    def journal(self, day):
        return json.loads(FakeS3.objects[
            f"eduvision/gearbox-live/_days/{day}.json"][0])["sets"]

    def test_parallel_submissions_are_all_noted(self):
        # Kilkanaście instancji Lambdy zaczyna analizę w tej samej chwili.
        hashes = [LiveReport.photo_hash(f"https://x.org/{n}.jpg")
                  for n in range(16)]
        cleaners = [live_report._Cleaner(live_report._open_store(
            None, None, None, None), name) for name in hashes]
        with on_day("2027-01-05"):
            for cleaner in cleaners:
                cleaner.start()
            for cleaner in cleaners:
                cleaner.join(30)
        self.assertEqual([c.error for c in cleaners], [None] * 16)
        self.assertEqual(sorted(self.journal("2027-01-05")), sorted(hashes))

    def test_storage_without_conditional_writes(self):
        FakeS3.conditional = False
        first = self.submit("a", "2027-01-05")
        second = self.submit("b", "2027-01-05")
        self.assertEqual(self.journal("2027-01-05"), [first.hash, second.hash])

    def test_cleaner_does_not_block(self):
        # Serwer nie odpowiada sprzątaczowi, a init i upload kończą pracę.
        FakeS3.days_open.clear()
        self.addCleanup(FakeS3.days_open.set)
        live = LiveReport.init(self.photos)
        live.upload("state.json", {"stage": "tag"})
        self.assertEqual(live.read_json("state.json"), {"stage": "tag"})
        self.assertTrue(live.cleaner._thread.is_alive())
        self.assertTrue(live.cleaner._thread.daemon)   # nie trzyma procesu
        FakeS3.days_open.set()
        live.cleaner.join(30)
        self.assertFalse(live.cleaner._thread.is_alive())
        self.assertIsNone(live.cleaner.error)

    def test_missing_configuration(self):
        os.environ.pop("S3_BUCKET_URI")
        with self.assertRaises(LiveReportError):
            LiveReport.init(self.photos)


if __name__ == "__main__":
    unittest.main()
