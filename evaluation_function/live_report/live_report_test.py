import base64
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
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


class TestPhotoHash(unittest.TestCase):

    def test_same_photo_in_other_resolution_and_format(self):
        img = photo(1)
        w, h = img.size
        variants = [
            encode(img, "PNG"),
            encode(img, quality=90),
            encode(img.resize((w // 2, h // 2), Image.LANCZOS), quality=80),
            encode(img.resize((w // 4, h // 4), Image.BICUBIC), quality=75),
            encode(img.resize((w // 3, h // 3), Image.BILINEAR), "PNG"),
        ]
        hashes = {LiveReport.photo_hash(v) for v in variants}
        self.assertEqual(len(hashes), 1)
        self.assertRegex(hashes.pop(), r"^[0-9a-f]{20}$")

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
        # ta sama scena zapisana już obrócona (np. PNG) ma mieć ten sam hash.
        img = photo(4)
        exif = Image.Exif()
        exif[0x0112] = 6
        stored = img.transpose(Image.Transpose.ROTATE_90)
        with_tag = encode(stored, quality=95, exif=exif.tobytes())
        self.assertEqual(LiveReport.image_hash(with_tag),
                         LiveReport.image_hash(encode(img, "PNG")))
        self.assertNotEqual(LiveReport.image_hash(encode(stored, "PNG")),
                            LiveReport.image_hash(encode(img, "PNG")))

    def test_bad_input(self):
        with self.assertRaises(LiveReportError):
            LiveReport.photo_hash([])
        with self.assertRaises(LiveReportError):
            LiveReport.photo_hash(b"not an image")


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

    def _key(self):
        path = urllib.parse.urlsplit(self.path).path
        return urllib.parse.unquote(path.split("/", 2)[2]) \
            if path.count("/") >= 2 else ""

    def _reply(self, code, body=b"", ctype="application/xml"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        body = self.rfile.read(int(self.headers["Content-Length"] or 0))
        FakeS3.requests_seen.append(("PUT", self._key(), dict(self.headers)))
        FakeS3.objects[self._key()] = (body, self.headers["Content-Type"])
        self._reply(200)

    def do_GET(self):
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

    def test_missing_configuration(self):
        os.environ.pop("S3_BUCKET_URI")
        with self.assertRaises(LiveReportError):
            LiveReport.init(self.photos)


if __name__ == "__main__":
    unittest.main()
