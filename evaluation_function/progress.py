"""
Postęp analizy na żywo — zrzuty etapów dla raportu HTML.

Analiza po każdym etapie dopisuje zdarzenie do stanu zgłoszenia i nadpisuje
plik <run>/state.json; zdjęcia (pomniejszone) zapisywane są raz, jako
osobne pliki <run>/img/<nazwa>.jpg. Strona raportu co chwilę pobiera
state.json i pokazuje zdarzenia, których jeszcze nie miała (pole seq).

Wszystko (budowanie danych z raportów etapów, miniatury, zapis) robi jeden
wątek w tle, po kolei: analiza nie czeka na zapis, a błąd zapisu nie
przerywa analizy (tylko wpis w logu). Kolejne zapisy state.json są łączone
— zapisywany jest tylko najnowszy stan.

Magazyn: obiekt z metodą put(ścieżka, bajty, typ). LocalStore — folder
(testy lokalne, EDUVISION_PROGRESS_DIR); LiveStore — LiveReport
(live_report/: bucket S3 feedbacku albo jego tryb lokalny), identyfikator
= inputs.report_hash(response), z adresów zdjęć (preview pokazuje ten sam
link: report_link(response)).

Format state.json (wersja 1):
    {"version": 1, "run": <identyfikator>, "started": <czas unix>,
     "finished": bool,
     "events": [{"seq": 1, "t": 0.0, "stage": "tag", "state": "started",
                 "message": "...", "progress": {"done", "total"} | null,
                 "data": {...} | null}]}
    stage: tag, exif, camera, yolo, cad, fuse, check, result
    state: started, progress, done, failed
"started" zmienia się przy każdej analizie — strona po nim rozpoznaje
ponowne wysłanie tych samych zdjęć (ten sam identyfikator).

Zmienne środowiskowe:
    EDUVISION_PROGRESS_DIR  folder magazynu lokalnego (pierwszeństwo)
    S3_BUCKET_URI albo      bez EDUVISION_PROGRESS_DIR: zapis przez
    EDUVISION_LIVE_LOCAL=1  LiveReport (chmura albo jego tryb lokalny)
    EDUVISION_LIVE=0        wyłącza zapis przez LiveReport
Bez żadnej z nich (i bez magazynu podanego w kodzie) postęp jest wyłączony.
"""

import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

VERSION = 1
THUMB_SIDE = 1280          # dłuższy bok miniatury zdjęcia (px)
THUMB_QUALITY = 80         # jakość JPEG miniatury
POLYGON_EPSILON_PX = 1.0   # uproszczenie obrysu maski (px miniatury)
CLOSE_TIMEOUT_S = 10.0     # najdłużej tyle analiza czeka na ostatni zapis
LINK_TIMEOUT_S = 15.0      # preview: longest wait for the link (cold start)

# Teksty dla ucznia (UI po angielsku).
MESSAGES = {
    "tag": "Looking for the marker in your photos",
    "exif": "Reading photo details",
    "camera": "Working out where each photo was taken from",
    "yolo": "Detecting parts",
    "cad": "Fitting 3D models to the parts in each photo",
    "fuse": "Combining the photos into one 3D model",
    "check": "Checking the assembly",
    "yolo_all": "Detecting parts (no marker found)",
    "check_all": "Checking the parts",
}
# Klucz etapu w raporcie (tryb bez tagu używa tych samych widoków).
STAGE_NAMES = {"yolo_all": "yolo", "check_all": "check"}

_ACTIVE = None             # Reporter bieżącej analizy (licznik zdjęć YOLO)


def _log(text):
    print(f"[eduvision] progress: {text}", file=sys.stderr, flush=True)


def run_id(images):
    """Identyfikator zgłoszenia: SHA-256 skrótów kolejnych zdjęć
    (images: [(nazwa, bajty)]) — 32 znaki szesnastkowe."""
    digest = hashlib.sha256()
    for _, data in images:
        digest.update(hashlib.sha256(data).digest())
    return digest.hexdigest()[:32]


# ------------------------------------------------------------------ magazyn

class LocalStore:
    """Magazyn w folderze: <folder>/<ścieżka>. Zapis przez plik tymczasowy
    i zamianę nazwy — strona nigdy nie wczyta połowy pliku."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def put(self, path, data, content_type=None):
        target = self.folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, target)


class LiveStore:
    """Magazyn przez LiveReport (live_report/). LiveReport.init (hash
    zdjęć, przygotowanie folderu, wgranie strony) trwa kilka sekund, więc
    robi go prepare() w wątku w tle reportera, a nie start analizy.
    Ścieżki "<run>/plik" zapisywane są jako "plik" w folderze z hashem.
    run: hash policzony z adresów zdjęć; None — LiveReport policzy go ze
    zdjęć."""

    def __init__(self, images, run=None):
        self.images = images
        self.run = run
        self.live = None

    def prepare(self):
        """Inicjalizacja LiveReport; zwraca identyfikator (hash zdjęć)."""
        from .live_report.live_report import LiveReport
        self.live = LiveReport.init(list(self.images), report_hash=self.run)
        _log(f"report {self.live.report_url()}")
        return self.live.hash

    def put(self, path, data, content_type=None):
        name = path.split("/", 1)[1] if "/" in path else path
        self.live.upload(name, data, content_type)


class _NullStore:
    """Magazyn wyłączony (nieudane przygotowanie) — zapisy pomijane."""

    def put(self, path, data, content_type=None):
        pass


def _progress_dir():
    return os.environ.get("EDUVISION_PROGRESS_DIR", "").strip()


def live_enabled():
    """True when the analysis saves its progress through LiveReport."""
    return (not _progress_dir()
            and os.environ.get("EDUVISION_LIVE", "1") != "0"
            and bool(os.environ.get("S3_BUCKET_URI", "").strip()
                     or os.environ.get("EDUVISION_LIVE_LOCAL") == "1"))


def default_store(images=(), run=None):
    if _progress_dir():
        return LocalStore(_progress_dir())
    if images and live_enabled():
        return LiveStore(images, run)
    return None


def report_link(response):
    """
    Link to the live report of this submission, for the preview: the same
    folder the analysis will write to after the student submits.

    None when the link would not work: no readable photos, live reports
    turned off, storage not available. The storage is checked in a daemon
    thread, so slow storage delays the preview by at most LINK_TIMEOUT_S;
    the check then goes on and the next preview can use its result.
    """
    if not live_enabled():
        return None
    result = []

    def work():
        try:
            from .inputs import report_hash
            from .live_report.live_report import LiveReport
            photos = report_hash(response)
            if photos:
                result.append(LiveReport.link(photos, publish=True))
        except Exception as exc:
            _log(f"no report link: {exc!r}")

    thread = threading.Thread(target=work, daemon=True, name="report-link")
    thread.start()
    thread.join(LINK_TIMEOUT_S)
    if thread.is_alive():
        _log("no report link: the storage did not answer in time")
    return result[0] if result else None


# --------------------------------------------------------------- reporter

class Reporter:
    """Zdarzenia jednej analizy. Metody wywoływane z analizy tylko kolejkują
    pracę (nie rzucają wyjątków); wątek w tle buduje dane i zapisuje."""

    def __init__(self, store, run, input_dir, config):
        self.store = store
        self.run = run
        self.input_dir = Path(input_dir)
        self.config = config
        self.started = time.time()
        self.events = []
        self.finished = False
        self.saved = False          # the final state.json is in the storage
        self.thumbs = {}            # nazwa zdjęcia -> {file, scale}
        self.yolo_total = 0
        self.yolo_done = 0
        self.errors = 0
        self.tasks = queue.Queue()
        self.thread = threading.Thread(target=self._loop, daemon=True,
                                       name="progress")
        self.thread.start()
        if hasattr(store, "prepare"):
            self._enqueue(self._prepare)
        self._enqueue(self._emit, "tag", "started", MESSAGES["tag"])

    def _prepare(self):
        """Magazyn z przygotowaniem (LiveStore): identyfikator z magazynu;
        błąd — postęp wyłączony, analiza idzie dalej."""
        try:
            self.run = self.store.prepare()
        except Exception as exc:
            _log(f"disabled: {exc!r}")
            self.store = _NullStore()

    # ------------------------------------------------ wywołania z analizy

    def step_started(self, key):
        if key == "tag":
            return                  # zgłoszone na starcie
        if key in ("yolo", "yolo_all"):
            # Liczba zdjęć od razu (wątek w tle może jeszcze robić
            # miniatury): YOLO liczy zdjęcia z tagiem, bez tagu — wszystkie.
            self.yolo_done = 0
            self.yolo_total = self._yolo_total(key)
        # Tryb bez tagu: części szukane na wszystkich zdjęciach (strona
        # pokazuje wtedy zdjęcia bez tagu jako używane).
        data = {"all_images": True} if key == "yolo_all" else None
        self._enqueue(self._emit, key, "started",
                      MESSAGES.get(key, key), data=data)

    def step_finished(self, key, ok, seconds):
        self._enqueue(self._finish_step, key, ok, seconds)

    def photo_detected(self):
        """Kolejne zdjęcie po predykcji YOLO (wywoływane z detect_parts)."""
        self.yolo_done += 1
        done, total = self.yolo_done, self.yolo_total
        if total:
            done = min(done, total)
        self._enqueue(self._emit, "yolo", "progress",
                      f"Detecting parts on photo {done} of {total or '?'}",
                      progress={"done": done, "total": total or None})

    def _yolo_total(self, key):
        try:
            if key == "yolo":
                report = self._load(self.config.APRILTAG_REPORT_PATH)
                return sum(1 for e in report if e.get("status") == "ACCEPTED")
            return sum(1 for p in self.input_dir.iterdir() if p.is_file())
        except Exception:
            return 0

    def close(self, failed=None):
        """Koniec analizy: zdarzenie wyniku i oczekiwanie na ostatni zapis
        (najdłużej CLOSE_TIMEOUT_S)."""
        global _ACTIVE
        if _ACTIVE is self:
            _ACTIVE = None
        self._enqueue(self._finish_run, failed)
        self.tasks.put(None)
        self.thread.join(CLOSE_TIMEOUT_S)
        if self.thread.is_alive():
            _log("the last update was not saved in time")

    def report_url(self):
        """After close(): link to the report, or None when there is no page
        (other storage) or the final state was not saved."""
        live = getattr(self.store, "live", None)
        return live.report_url() if live is not None and self.saved else None

    # ----------------------------------------------------------- wątek

    def _enqueue(self, function, *args, **kwargs):
        self.tasks.put((function, args, kwargs))

    def _loop(self):
        dirty = False
        while True:
            try:
                task = self.tasks.get(timeout=0.05 if dirty else None)
            except queue.Empty:
                self._save()        # kolejka pusta — zapis najnowszego stanu
                dirty = False
                continue
            if task is None:
                break
            function, args, kwargs = task
            try:
                function(*args, **kwargs)
            except Exception as exc:
                self._error(f"{function.__name__}: {exc!r}")
            dirty = True
        if dirty or self.finished:
            self._save()

    def _error(self, text):
        self.errors += 1
        if self.errors <= 5:
            _log(text)

    def _save(self):
        state = {"version": VERSION, "run": self.run,
                 "started": round(self.started, 3),
                 "finished": self.finished, "events": self.events}
        data = json.dumps(state, ensure_ascii=False,
                          separators=(",", ":")).encode("utf-8")
        try:
            self.store.put(f"{self.run}/state.json", data, "application/json")
            self.saved = self.finished
        except Exception as exc:
            self._error(f"cannot save state.json: {exc!r}")

    def _emit(self, stage, state, message, progress=None, data=None):
        self.events.append({
            "seq": len(self.events) + 1,
            "t": round(time.time() - self.started, 1),
            "stage": STAGE_NAMES.get(stage, stage),
            "state": state,
            "message": message,
            "progress": progress,
            "data": data,
        })

    # ------------------------------------------------------ dane etapów

    def _finish_step(self, key, ok, seconds):
        stage = STAGE_NAMES.get(key, key)
        builder = getattr(self, f"_data_{stage}", None)
        data = None
        if ok and builder is not None:
            try:
                data = builder()
            except Exception as exc:
                self._error(f"data for {key}: {exc!r}")
        if data is not None:
            data["seconds"] = seconds
        message = (_done_message(stage, data) if ok
                   else "This step could not be completed")
        self._emit(key, "done" if ok else "failed", message, data=data)

    def _load(self, path):
        with open(path, encoding="utf-8") as file:
            return json.load(file)

    def _data_tag(self):
        report = self._load(self.config.APRILTAG_REPORT_PATH)
        images = []
        for entry in report:
            name = entry["image"]
            thumb = self._thumbnail(name, entry.get("image_width"),
                                    entry.get("image_height"))
            tag = (entry.get("detections") or [None])[0]
            images.append({
                "name": name,
                "status": entry.get("status"),
                "reasons": entry.get("reason") or [],
                "warnings": entry.get("warnings") or [],
                "width": entry.get("image_width"),
                "height": entry.get("image_height"),
                "tag_corners": _round_points(tag["corners"]) if tag else None,
                "thumb": thumb,
            })
        accepted = sum(1 for i in images if i["status"] == "ACCEPTED")
        return {"images": images, "accepted": accepted}

    def _thumbnail(self, name, width=None, height=None):
        """Miniatura zdjęcia (raz na zdjęcie) -> {"file", "width", "height",
        "scale"} albo None. scale: px miniatury na px oryginału (width,
        height — rozmiar oryginału z raportu etapu). cv2.imread obraca
        zdjęcie wg EXIF — jak etapy analizy, więc współrzędne z raportów
        pasują do miniatury."""
        if name in self.thumbs:
            return self.thumbs[name]
        import cv2
        # Dekodowanie w połowie rozdzielczości — kilka razy szybsze.
        image = cv2.imread(str(self.input_dir / name),
                           cv2.IMREAD_REDUCED_COLOR_2)
        if image is None:
            return None
        if not width or not height:
            height, width = (2 * s for s in image.shape[:2])
        side = max(width, height)
        target = min(THUMB_SIDE, side)
        size = (max(1, round(width * target / side)),
                max(1, round(height * target / side)))
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY,
                                                   THUMB_QUALITY])
        if not ok:
            return None
        # Nazwa tylko ze znaków A-Z a-z 0-9 . _ - (LiveReport zamienia
        # pozostałe na "_" — strona musi dostać tę samą nazwę).
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip(".")
        file = f"img/{stem or 'photo'}.jpg"
        used = {t["file"] for t in self.thumbs.values() if t}
        if file in used:
            file = f"img/{stem or 'photo'}_{len(self.thumbs) + 1}.jpg"
        self.store.put(f"{self.run}/{file}", encoded.tobytes(), "image/jpeg")
        info = {"file": file, "width": size[0], "height": size[1],
                "scale": round(target / side, 6)}
        self.thumbs[name] = info
        return info

    def _data_exif(self):
        return {}

    def _data_camera(self):
        report = self._load(self.config.CAMERA_POSES_PATH)
        images = []
        for entry in report.get("images", []):
            images.append({
                "name": entry["image"],
                "status": entry.get("status"),
                "reasons": entry.get("reasons") or [],
                "K": entry.get("K"),
                "T_world_camera": entry.get("T_world_camera"),
                "position_mm": entry.get("camera_position_world_mm"),
                "distance_mm": entry.get("distance_to_tag_mm"),
            })
        coverage = report.get("coverage") or {}
        return {"images": images, "summary": report.get("summary"),
                "warnings": coverage.get("warnings") or []}

    def _data_yolo(self):
        report = self._load(self.config.DETECTIONS_PATH)
        images, total = [], {}
        for entry in report.get("images", []):
            thumb = self._thumbnail(entry["image"], entry.get("image_width"),
                                    entry.get("image_height"))
            epsilon = POLYGON_EPSILON_PX / thumb["scale"] if thumb else 3.0
            detections = []
            for det in entry.get("detections", []):
                if det.get("role", "part") != "part":
                    continue
                detections.append({
                    "id": det["id"],
                    "class": det["class_name"],
                    "confidence": round(det.get("confidence", 0), 3),
                    "polygon": _simplify(det.get("polygon_px"), epsilon),
                    "bbox": [round(float(v), 1)
                             for v in det.get("mask_bbox_xyxy") or []],
                })
            # Liczniki z samych części (role "part") — bez cech innej części
            # (gear_small = zębnik koła gear_big), jak w kontroli etapu.
            counts = {}
            for det in detections:
                counts[det["class"]] = counts.get(det["class"], 0) + 1
            for name, count in counts.items():
                total[name] = max(total.get(name, 0), count)
            images.append({"name": entry["image"],
                           "width": entry.get("image_width"),
                           "height": entry.get("image_height"),
                           "counts": counts,
                           "detections": detections, "thumb": thumb})
        return {"images": images, "max_counts": total}

    def _data_cad(self):
        report = self._load(self.config.PART_POSES_PATH)
        parts = [{"id": p.get("detection_id"), "image": p.get("image"),
                  "class": p.get("class_name"), "status": p.get("status"),
                  "iou": (p.get("fit") or {}).get("iou")}
                 for p in report.get("parts", [])]
        return {"parts": parts, "summary": report.get("summary")}

    def _data_fuse(self):
        report = self._load(self.config.FUSED_PARTS_PATH)
        try:
            colors = self._part_colors(report.get("parts", []))
        except Exception as exc:
            self._error(f"part colors: {exc!r}")
            colors = {}
        models = getattr(self.config, "PART_MODELS", {})
        parts = [{"id": p["id"], "class": p["class_name"],
                  "status": p.get("status"), "warnings": p.get("warnings"),
                  "center_mm": p.get("center_world_mm"),
                  "axis": p.get("axis_world"),
                  "T_world_part_mm": p.get("T_world_part_mm"),
                  "views": p.get("n_views"), "images": p.get("images"),
                  "shaft": p.get("shaft"),
                  "iou": (p.get("fit") or {}).get("mean_iou"),
                  "model": (models.get(p.get("class_id")) or {}).get("stl"),
                  "color": colors.get(p["id"]),
                  # Klasa zmieniona w 3D (np. spacer krótki -> długi):
                  # strona wyjaśnia, czemu różni się od etykiet na zdjęciach.
                  "switched_from": (p.get("class_shaft_check")
                                    or {}).get("switched_from"),
                  "observations": p.get("observations")}
                 for p in report.get("parts", [])]
        shafts = [{"id": s["id"], "members": s.get("members"),
                   "axis": s.get("axis_world"),
                   "point_mm": s.get("point_world_mm")}
                  for s in report.get("shafts", [])]
        try:
            rods = self._shaft_rods(report)
        except Exception as exc:
            self._error(f"shaft rods: {exc!r}")
            rods = []
        return {"parts": parts, "shafts": shafts, "rods": rods,
                "counts": report.get("class_counts")}

    def _part_colors(self, parts):
        """Kolor części ze zdjęć (#rrggbb): mediana Lab jej obserwacji —
        jak view_assembly.observed_colors."""
        import cv2
        import numpy as np
        detections = self._load(self.config.DETECTIONS_PATH)
        lab_by_id = {d["id"]: d["color_lab"]
                     for image in detections.get("images", [])
                     for d in image.get("detections", [])
                     if d.get("color_lab")}
        colors = {}
        for part in parts:
            labs = [lab_by_id[o] for o in part.get("observations") or []
                    if o in lab_by_id]
            if not labs:
                continue
            lab = np.median(np.array(labs), axis=0).astype(np.uint8)
            b, g, r = cv2.cvtColor(lab.reshape(1, 1, 3),
                                   cv2.COLOR_LAB2BGR)[0, 0]
            colors[part["id"]] = f"#{r:02x}{g:02x}{b:02x}"
        return colors

    def _shaft_rods(self, report):
        """Odcinki wałków do widoku 3D: [{"from", "to", "diameter"}] (mm,
        układ świata) — te same reguły co view_assembly.shaft_geometry:
        wałek silnika od czoła silnika do końca osadzonego koła, wałki kół
        z zapasem poza skrajne części."""
        import numpy as np
        config = self.config
        parts = report.get("parts", [])
        by_id = {p["id"]: p for p in parts}
        models = getattr(config, "PART_MODELS", {})

        def extent(part, point, direction):
            spec = models.get(part.get("class_id")) or {}
            vertices = _stl_vertices(Path(config.CAD_DIR) / spec["stl"])
            T = np.array(part["T_world_part_mm"], dtype=float)
            world = vertices @ T[:3, :3].T + T[:3, 3]
            t = (world - point) @ direction
            return float(t.min()), float(t.max())

        def rod(point, direction, start, end, diameter):
            return {"from": _round_vector(point + direction * start),
                    "to": _round_vector(point + direction * end),
                    "diameter": float(diameter)}

        rods, motor_members = [], set()
        source = getattr(config, "DRIVE_SOURCE_CLASS", 5)
        for engine in parts:
            if engine.get("class_id") != source:
                continue
            T = np.array(engine["T_world_part_mm"], dtype=float)
            point, direction = T[:3, 3], T[:3, 2]
            mounted = [p for p in parts
                       if (p.get("mount") or {}).get("accepted")
                       and p["mount"].get("parent") == engine["id"]]
            if not mounted:
                continue
            motor_members.add(engine["id"])
            motor_members.update(p["id"] for p in parts
                                 if (p.get("mount") or {}).get("parent")
                                 == engine["id"])
            e0, e1 = extent(engine, point, direction)
            for gear in mounted:
                g0, g1 = extent(gear, point, direction)
                start, end = ((e1 - 0.5, g1) if (g0 + g1) / 2 >= (e0 + e1) / 2
                              else (g0, e0 + 0.5))
                rods.append(rod(point, direction, start, end,
                                getattr(config, "MOTOR_SHAFT_DIAMETER_MM",
                                        3.0)))
        margin = getattr(config, "SHAFT_VISUAL_MARGIN_MM", 10.0)
        for shaft in report.get("shafts", []):
            members = [by_id[m] for m in shaft.get("members", [])
                       if m in by_id]
            if (not shaft.get("accepted") or not members
                    or motor_members & set(shaft["members"])):
                continue
            point = np.array(shaft["point_world_mm"], dtype=float)
            direction = np.array(shaft["axis_world"], dtype=float)
            direction /= np.linalg.norm(direction)
            ranges = [extent(m, point, direction) for m in members]
            rods.append(rod(point, direction,
                            min(r[0] for r in ranges) - margin,
                            max(r[1] for r in ranges) + margin,
                            getattr(config, "SHAFT_VISUAL_DIAMETER_MM", 3.0)))
        return rods

    def _data_check(self):
        report = self._load(self.config.ASSEMBLY_CHECK_PATH)
        assemblies = [{"name": a.get("name"), "verdict": a.get("verdict"),
                       "reasons": a.get("reasons") or [],
                       "uncertain": a.get("uncertain") or [],
                       "counts": a.get("counts"),
                       "binding": a.get("binding"),
                       "problems": self._problems(a)}
                      for a in report.get("assemblies", [])]
        drive = [{"part": d.get("part"), "class": d.get("class_name"),
                  "driven": d.get("driven"),
                  "speed_vs_motor": d.get("speed_vs_motor"),
                  "direction": d.get("direction"), "rpm": d.get("rpm"),
                  "driven_by": d.get("driven_by")}
                 for d in report.get("drive_train", [])]
        return {"inventory": report.get("inventory"),
                "meshes": report.get("gear_meshes") or [],
                "drive_train": drive, "assemblies": assemblies}

    @staticmethod
    def _problems(assembly):
        """Niespełnione relacje etapu z częściami, których dotyczą (strona
        oznacza je na czerwono). gear_meshes zawiera tylko poprawne
        zazębienia, więc złe pary są wyłącznie tutaj. parts: None = część,
        której brakuje (jej klasa w roles)."""
        problems = []
        for relation in assembly.get("relations") or []:
            if relation.get("result") != "ERROR":
                continue
            measured = relation.get("measurement") or {}
            problems.append({
                "type": relation.get("type"),
                "roles": relation.get("roles") or [],
                "parts": relation.get("parts") or [],
                "detail": relation.get("detail") or "",
                **{key: measured.get(key) for key in (
                    "a_section", "b_section", "center_distance_mm",
                    "required_mm", "deviation_mm")}})
        return problems

    def _finish_run(self, failed):
        check = next((e["data"] for e in reversed(self.events)
                      if e["stage"] == "check" and e["state"] == "done"
                      and e["data"]), None)
        verdicts = [a["verdict"] for a in (check or {}).get("assemblies", [])]
        if verdicts:
            verdict = ("PASSED" if all(v == "PASSED" for v in verdicts)
                       else "FAILED" if "FAILED" in verdicts
                       else "CANNOT ASSESS")
            self._emit("result", "done", f"Result: {verdict}",
                       data={"verdict": verdict,
                             "seconds": round(time.time() - self.started, 1)})
        else:
            self._emit("result", "failed",
                       "The analysis could not be completed"
                       + (f" (step: {failed})" if failed else ""),
                       data={"verdict": "CANNOT ASSESS"})
        self.finished = True


def _done_message(stage, data):
    data = data or {}
    if stage == "tag":
        images = data.get("images") or []
        return (f"Marker found in {data.get('accepted', 0)} of "
                f"{_count(len(images), 'photo')}")
    if stage == "camera":
        ok = sum(1 for i in data.get("images", [])
                 if i.get("status") in ("OK", "LOW_CONFIDENCE"))
        return f"Camera position found for {_count(ok, 'photo')}"
    if stage == "yolo":
        parts = sum((data.get("max_counts") or {}).values())
        photos = _count(len(data.get("images", [])), "photo")
        return f"Detected parts in {photos}"\
            + (f" (up to {parts} per photo)" if parts else "")
    if stage == "cad":
        return f"3D models fitted ({len(data.get('parts', []))} in total)"
    if stage == "fuse":
        return f"{_count(len(data.get('parts', [])), 'part')} placed in 3D"
    if stage == "check":
        verdicts = [a.get("verdict") for a in data.get("assemblies", [])]
        return "Assembly checked" + (f": {', '.join(verdicts)}"
                                     if verdicts else "")
    return "Done"


def _count(number, noun):
    """"1 photo", "2 photos" (UI po angielsku)."""
    return f"{number} {noun}" + ("" if number == 1 else "s")


_STL_CACHE = {}


def _stl_vertices(path):
    """Wierzchołki modelu STL (mm, układ CAD) jako tablica N×3 — raz na
    proces. Binarny STL czytany wprost (numpy), inny przez Open3D."""
    import numpy as np
    key = str(path)
    if key not in _STL_CACHE:
        data = Path(path).read_bytes()
        count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else 0
        if len(data) == 84 + 50 * count:
            record = np.dtype([("normal", "<f4", 3),
                               ("vertices", "<f4", (3, 3)),
                               ("attribute", "<u2")])
            triangles = np.frombuffer(data, dtype=record, count=count,
                                      offset=84)
            vertices = triangles["vertices"].reshape(-1, 3).astype(float)
        else:
            import open3d as o3d
            vertices = np.asarray(
                o3d.io.read_triangle_mesh(key).vertices, dtype=float)
        _STL_CACHE[key] = vertices
    return _STL_CACHE[key]


def _round_vector(vector):
    return [round(float(v), 2) for v in vector]


def _round_points(points):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in points]


def _simplify(polygon, epsilon):
    """Obrys maski uproszczony (Douglas-Peucker) do całkowitych px."""
    if not polygon or len(polygon) < 3:
        return polygon
    import cv2
    import numpy as np
    points = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    simple = cv2.approxPolyDP(points, float(epsilon), True).reshape(-1, 2)
    if len(simple) < 3:
        simple = points.reshape(-1, 2)
    return [[int(round(x)), int(round(y))] for x, y in simple]


# ------------------------------------------------------------ start, YOLO

def start(images, input_dir, config, store=None, run=None):
    """Reporter tej analizy albo None (postęp wyłączony / błąd)."""
    global _ACTIVE
    store = store or default_store(images, run)
    if store is None:
        return None
    try:
        reporter = Reporter(store, run or run_id(images), input_dir, config)
    except Exception as exc:
        _log(f"disabled: {exc!r}")
        return None
    _ACTIVE = reporter
    return reporter


def count_predictions(detect_parts):
    """Licznik zdjęć etapu YOLO: model.predict zgłasza kolejne zdjęcie
    aktywnemu reporterowi (bez reportera — bez zmian). Raz na proces."""
    original = detect_parts.load_model
    if getattr(original, "_counts_predictions", False):
        return

    def load_model():
        model = original()
        if not getattr(model, "_counts_predictions", False):
            predict = model.predict

            def counted_predict(*args, **kwargs):
                result = predict(*args, **kwargs)
                reporter = _ACTIVE
                if reporter is not None:
                    try:
                        reporter.photo_detected()
                    except Exception:
                        pass
                return result

            model.predict = counted_predict
            model._counts_predictions = True
        return model

    load_model._counts_predictions = True
    detect_parts.load_model = load_model
