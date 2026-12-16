"""
progress.py: zdarzenia etapów w state.json (kolejność, dane, miniatury),
błąd magazynu nie przerywa analizy, bez magazynu postęp jest wyłączony.
Raporty etapów są tu małymi plikami JSON (bez modeli i prawdziwej analizy).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from . import progress


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _fake_output(folder):
    """Minimalne raporty etapów jak w analizie (te pola, których używa
    progress.py)."""
    out = folder / "output"
    out.mkdir()
    _write(out / "apriltag_report.json", [
        {"image": "A.jpg", "status": "ACCEPTED", "reason": ["OK"],
         "image_width": 300, "image_height": 400, "warnings": [],
         "detections": [{"corners": [[10, 10], [50, 10], [50, 50],
                                     [10, 50]]}]},
        {"image": "B.jpg", "status": "REJECTED", "reason": ["no tag"],
         "image_width": 300, "image_height": 400, "detections": []},
    ])
    _write(out / "camera_poses.json", {
        "images": [{"image": "A.jpg", "status": "OK", "reasons": ["OK"],
                    "K": [[300, 0, 150], [0, 300, 200], [0, 0, 1]],
                    "T_world_camera": np.eye(4).tolist(),
                    "camera_position_world_mm": [0, -100, 150],
                    "distance_to_tag_mm": 180}],
        "summary": {"OK": 1}, "coverage": {"warnings": []}})
    circle = [[int(150 + 60 * np.cos(a)), int(200 + 60 * np.sin(a))]
              for a in np.linspace(0, 2 * np.pi, 200, endpoint=False)]
    _write(out / "detections.json", {"images": [{
        "image": "A.jpg", "image_width": 300, "image_height": 400,
        "class_counts": {"gear_big": 1},
        "detections": [{"id": "A#0", "class_name": "gear_big",
                        "role": "part", "confidence": 0.91234,
                        "polygon_px": circle,
                        "mask_bbox_xyxy": [90, 140, 210, 260]}]}]})
    _write(out / "part_poses.json", {"parts": [
        {"detection_id": "A#0", "image": "A.jpg", "class_name": "gear_big",
         "status": "OK", "fit": {"iou": 0.95}}], "summary": {"OK": 1}})
    _write(out / "fused_parts.json", {"parts": [
        {"id": "P0", "class_name": "gear_big", "status": "CONFIRMED",
         "center_world_mm": [0, 0, 10], "axis_world": [0, 0, 1],
         "T_world_part_mm": np.eye(4).tolist(), "n_views": 2,
         "images": ["A.jpg"], "shaft": "S0", "fit": {"mean_iou": 0.9}}],
        "shafts": [{"id": "S0", "members": ["P0"], "axis_world": [0, 0, 1],
                    "point_world_mm": [0, 0, 0]}],
        "class_counts": {"gear_big": 1}})
    _write(out / "assembly_check.json", {
        "inventory": {"parts": {"gear_big": 1}},
        "gear_meshes": [], "drive_train": [
            {"part": "P0", "class_name": "gear_big", "driven": True,
             "speed_vs_motor": 0.5, "direction": "opposite", "rpm": 4000}],
        "assemblies": [{"name": "Stage", "verdict": "PASSED",
                        "reasons": []}]})
    return SimpleNamespace(
        APRILTAG_REPORT_PATH=out / "apriltag_report.json",
        CAMERA_POSES_PATH=out / "camera_poses.json",
        DETECTIONS_PATH=out / "detections.json",
        PART_POSES_PATH=out / "part_poses.json",
        FUSED_PARTS_PATH=out / "fused_parts.json",
        ASSEMBLY_CHECK_PATH=out / "assembly_check.json")


class _BrokenStore:
    def __init__(self):
        self.calls = 0

    def put(self, path, data, content_type=None):
        self.calls += 1
        raise OSError("storage unavailable")


class TestProgress(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.config = _fake_output(self.folder)
        self.input_dir = self.folder / "input"
        self.input_dir.mkdir()
        for name in ("A.jpg", "B.jpg"):
            cv2.imwrite(str(self.input_dir / name),
                        np.full((400, 300, 3), 128, np.uint8))
        self.images = [("A.jpg", b"a"), ("B.jpg", b"b")]

    def tearDown(self):
        progress._ACTIVE = None
        self.tmp.cleanup()

    def _run_all(self, store):
        reporter = progress.start(self.images, self.input_dir, self.config,
                                  store=store)
        for key in ("tag", "exif", "camera", "yolo", "cad", "fuse",
                    "check"):
            reporter.step_started(key)
            if key == "yolo":
                progress._ACTIVE.photo_detected()
            reporter.step_finished(key, True, 1.0)
        reporter.close()
        return reporter

    def test_run_id_depends_on_content_and_order(self):
        first = progress.run_id(self.images)
        self.assertEqual(first, progress.run_id(list(self.images)))
        self.assertNotEqual(first, progress.run_id(self.images[::-1]))
        self.assertEqual(len(first), 32)

    def test_events_data_and_thumbnails(self):
        store = progress.LocalStore(self.folder / "store")
        reporter = self._run_all(store)
        run_dir = self.folder / "store" / reporter.run
        state = json.loads((run_dir / "state.json").read_text("utf-8"))
        self.assertTrue(state["finished"])
        events = state["events"]
        self.assertEqual([e["seq"] for e in events],
                         list(range(1, len(events) + 1)))
        stages = [(e["stage"], e["state"]) for e in events]
        self.assertEqual(stages[0], ("tag", "started"))
        self.assertIn(("yolo", "progress"), stages)
        self.assertEqual(stages[-1], ("result", "done"))
        self.assertEqual(events[-1]["data"]["verdict"], "PASSED")

        tag = next(e for e in events if e["stage"] == "tag"
                   and e["state"] == "done")
        thumb = tag["data"]["images"][0]["thumb"]
        self.assertEqual(tag["data"]["accepted"], 1)
        self.assertTrue((run_dir / thumb["file"]).is_file())
        # Zdjęcie mniejsze niż THUMB_SIDE — bez powiększania.
        self.assertEqual((thumb["width"], thumb["height"]), (300, 400))
        self.assertEqual(thumb["scale"], 1.0)

        yolo = next(e for e in events if e["stage"] == "yolo"
                    and e["state"] == "progress")
        self.assertEqual(yolo["progress"], {"done": 1, "total": 1})
        det = next(e for e in events if e["stage"] == "yolo"
                   and e["state"] == "done")["data"]["images"][0][
                       "detections"][0]
        self.assertLess(len(det["polygon"]), 200)     # uproszczony obrys
        self.assertGreaterEqual(len(det["polygon"]), 8)
        self.assertEqual(det["confidence"], 0.912)

        check = next(e for e in events if e["stage"] == "check"
                     and e["state"] == "done")["data"]
        self.assertEqual(check["drive_train"][0]["speed_vs_motor"], 0.5)

    def test_scene_for_3d_view(self):
        """Kolory części ze zdjęć, modele STL i odcinki wałków (prawdziwe
        modele z gearbox/cad): wałek silnika od czoła silnika do końca
        osadzonego koła, wałek kół z zapasem za skrajną częścią."""
        cad = Path(__file__).parent / "gearbox" / "cad"
        out = self.folder / "output"
        engine = progress._stl_vertices(cad / "engine.stl")
        e_top = float(engine[:, 2].max())
        gear_T = np.eye(4)
        gear_T[2, 3] = e_top + 2.0              # koło nad czołem silnika
        wheel_T = np.eye(4)
        wheel_T[0, 3] = 15.0
        _write(out / "fused_parts.json", {"parts": [
            {"id": "P0", "class_id": 5, "class_name": "engine",
             "T_world_part_mm": np.eye(4).tolist(), "observations": []},
            {"id": "P1", "class_id": 4, "class_name": "driving_gear",
             "T_world_part_mm": gear_T.tolist(), "observations": ["A#1"],
             "mount": {"parent": "P0", "accepted": True}},
            {"id": "P2", "class_id": 2, "class_name": "gear_big",
             "T_world_part_mm": wheel_T.tolist(), "observations": ["A#0"],
             # Udawana zmiana klasy w 3D — strona ją wyjaśnia uczniowi.
             "class_shaft_check": {"switched_from": "gear_small"}}],
            "shafts": [{"id": "S1", "members": ["P2"], "accepted": True,
                        "axis_world": [0, 0, 1],
                        "point_world_mm": [15, 0, 0]}]})
        _write(out / "detections.json", {"images": [{"detections": [
            {"id": "A#0", "color_lab": [128, 128, 128]},
            {"id": "A#1", "color_lab": [54, 81, 67]}]}]})
        config = SimpleNamespace(
            FUSED_PARTS_PATH=out / "fused_parts.json",
            DETECTIONS_PATH=out / "detections.json", CAD_DIR=cad,
            PART_MODELS={2: {"stl": "big_gear.stl"},
                         4: {"stl": "driving_gear.stl"},
                         5: {"stl": "engine.stl"}},
            DRIVE_SOURCE_CLASS=5, MOTOR_SHAFT_DIAMETER_MM=3.0,
            SHAFT_VISUAL_DIAMETER_MM=3.0, SHAFT_VISUAL_MARGIN_MM=10.0)
        reporter = progress.Reporter.__new__(progress.Reporter)
        reporter.config, reporter.errors = config, 0
        data = reporter._data_fuse()
        self.assertEqual(reporter.errors, 0)

        parts = {p["id"]: p for p in data["parts"]}
        self.assertEqual(parts["P0"]["model"], "engine.stl")
        self.assertIsNone(parts["P0"]["color"])          # brak obserwacji
        gray = cv2.cvtColor(np.full((1, 1, 3), 128, np.uint8),
                            cv2.COLOR_LAB2BGR)[0, 0]
        self.assertEqual(parts["P2"]["color"],
                         "#" + "".join(f"{c:02x}" for c in gray[::-1]))
        self.assertRegex(parts["P1"]["color"], r"^#[0-9a-f]{6}$")
        self.assertEqual(parts["P2"]["switched_from"], "gear_small")
        self.assertEqual(parts["P2"]["observations"], ["A#0"])
        self.assertIsNone(parts["P1"]["switched_from"])

        self.assertEqual(len(data["rods"]), 2)
        motor, wheel = data["rods"]
        gear = progress._stl_vertices(cad / "driving_gear.stl")
        self.assertAlmostEqual(motor["from"][2], e_top - 0.5, places=1)
        self.assertAlmostEqual(motor["to"][2],
                               float(gear[:, 2].max()) + e_top + 2.0,
                               places=1)
        big = progress._stl_vertices(cad / "big_gear.stl")
        self.assertAlmostEqual(wheel["from"][2],
                               float(big[:, 2].min()) - 10.0, places=1)
        self.assertEqual(wheel["from"][:2], [15.0, 0.0])

    def test_no_tag_mode_marks_all_images(self):
        """Tryb bez tagu: yolo_all zgłaszany jako yolo z all_images i z
        liczbą wszystkich zdjęć; check_all jako check."""
        store = progress.LocalStore(self.folder / "store")
        reporter = progress.start(self.images, self.input_dir, self.config,
                                  store=store)
        reporter.step_finished("tag", True, 1.0)
        for key in ("yolo_all", "check_all"):
            reporter.step_started(key)
            if key == "yolo_all":
                progress._ACTIVE.photo_detected()
            reporter.step_finished(key, True, 1.0)
        reporter.close()
        events = json.loads((self.folder / "store" / reporter.run
                             / "state.json").read_text("utf-8"))["events"]
        started = next(e for e in events if e["stage"] == "yolo"
                       and e["state"] == "started")
        self.assertEqual(started["data"], {"all_images": True})
        progress_event = next(e for e in events if e["state"] == "progress")
        self.assertEqual(progress_event["progress"], {"done": 1, "total": 2})
        self.assertIn(("check", "done"),
                      [(e["stage"], e["state"]) for e in events])

    def test_failed_step_and_missing_result(self):
        store = progress.LocalStore(self.folder / "store")
        reporter = progress.start(self.images, self.input_dir, self.config,
                                  store=store)
        reporter.step_finished("tag", True, 1.0)
        reporter.step_started("camera")
        reporter.step_finished("camera", False, 1.0)
        reporter.close("camera")
        state = json.loads((self.folder / "store" / reporter.run
                            / "state.json").read_text("utf-8"))
        self.assertIn(("camera", "failed"),
                      [(e["stage"], e["state"]) for e in state["events"]])
        self.assertEqual(state["events"][-1]["state"], "failed")
        self.assertIn("camera", state["events"][-1]["message"])

    def test_failed_relations_are_passed_as_problems(self):
        """Złe pary kół są tylko w relacjach etapu (gear_meshes ma same
        poprawne) — strona dostaje je z częściami i powodem."""
        _write(self.config.ASSEMBLY_CHECK_PATH, {
            "gear_meshes": [], "drive_train": [], "assemblies": [{
                "name": "Stage", "verdict": "FAILED", "reasons": ["x"],
                "relations": [
                    {"type": "same_axis", "result": "OK",
                     "roles": ["gear_big#1", "long_spacer#1"],
                     "parts": ["P1", "P4"], "measurement": {}},
                    {"type": "mesh", "result": "ERROR",
                     "roles": ["driving_gear#1", "gear_big#1"],
                     "parts": ["P2", "P1"],
                     "detail": "axis distance does not match a mesh",
                     "measurement": {
                         "a_section": "main", "b_section": "big",
                         "center_distance_mm": 17.4, "required_mm": 15.0,
                         "deviation_mm": 2.4}},
                    {"type": "mesh", "result": "ERROR",
                     "roles": ["gear_big#1", "gear_big#2"],
                     "parts": ["P1", None],
                     "detail": "missing part: gear_big#2"}]}]})
        reporter = progress.Reporter.__new__(progress.Reporter)
        reporter.config = self.config
        wrong, missing = reporter._data_check()["assemblies"][0]["problems"]
        self.assertEqual(wrong["parts"], ["P2", "P1"])
        self.assertEqual(wrong["b_section"], "big")
        self.assertEqual(wrong["deviation_mm"], 2.4)
        self.assertEqual(missing["parts"], ["P1", None])
        self.assertIsNone(missing["deviation_mm"])

    def test_broken_store_does_not_raise(self):
        store = _BrokenStore()
        reporter = self._run_all(store)     # bez wyjątku
        self.assertGreater(store.calls, 0)
        self.assertFalse(reporter.thread.is_alive())
        self.assertGreater(reporter.errors, 0)

    def test_disabled_without_store(self):
        with mock.patch.dict(os.environ, {"EDUVISION_PROGRESS_DIR": "",
                                          "S3_BUCKET_URI": "",
                                          "EDUVISION_LIVE_LOCAL": ""}):
            self.assertIsNone(progress.start(self.images, self.input_dir,
                                             self.config))
        self.assertIsNone(progress._ACTIVE)

    def test_live_report_chosen_by_environment(self):
        env = {"EDUVISION_PROGRESS_DIR": "", "EDUVISION_LIVE_LOCAL": "",
               "S3_BUCKET_URI": "https://bucket.s3.eu-west-2.amazonaws.com"}
        with mock.patch.dict(os.environ, env):
            self.assertIsInstance(progress.default_store(self.images),
                                  progress.LiveStore)
            self.assertIsNone(progress.default_store())   # bez zdjęć
            with mock.patch.dict(os.environ, {"EDUVISION_LIVE": "0"}):
                self.assertIsNone(progress.default_store(self.images))
            with mock.patch.dict(os.environ,
                                 {"EDUVISION_PROGRESS_DIR": "x"}):
                self.assertIsInstance(progress.default_store(self.images),
                                      progress.LocalStore)

    def test_store_with_prepare_sets_run(self):
        """Magazyn z prepare() (LiveStore): identyfikator z magazynu
        (hash LiveReport), nieudane przygotowanie wyłącza tylko postęp."""
        class Prepared(progress.LocalStore):
            def prepare(self):
                return "photohash"

        reporter = self._run_all(Prepared(self.folder / "store"))
        self.assertEqual(reporter.run, "photohash")
        state = json.loads((self.folder / "store" / "photohash"
                            / "state.json").read_text("utf-8"))
        self.assertEqual(state["run"], "photohash")
        self.assertTrue(state["finished"])

        class Failing(progress.LocalStore):
            def prepare(self):
                raise OSError("no bucket")

        reporter = self._run_all(Failing(self.folder / "failing"))
        self.assertFalse(reporter.thread.is_alive())
        self.assertFalse((self.folder / "failing").exists())

    def test_live_store_writes_into_hash_folder(self):
        live = SimpleNamespace(uploads=[])
        live.upload = lambda name, data, ctype=None: live.uploads.append(
            (name, ctype))
        store = progress.LiveStore(self.images)
        store.live = live
        store.put("abc/img/A.jpg", b"x", "image/jpeg")
        store.put("abc/state.json", b"{}", "application/json")
        self.assertEqual(live.uploads, [("img/A.jpg", "image/jpeg"),
                                        ("state.json", "application/json")])

    def test_report_hash_from_urls_reaches_live_report(self):
        """Hash z adresów zdjęć (inputs.report_hash) -> folder raportu."""
        env = {"EDUVISION_PROGRESS_DIR": "", "EDUVISION_LIVE_LOCAL": "1"}
        with mock.patch.dict(os.environ, env):
            store = progress.default_store(self.images, "0123456789abcdef0123")
        live = SimpleNamespace(hash="0123456789abcdef0123",
                               report_url=lambda: "url")
        with mock.patch("evaluation_function.live_report.live_report."
                        "LiveReport.init", return_value=live) as init:
            self.assertEqual(store.prepare(), "0123456789abcdef0123")
        self.assertEqual(init.call_args.kwargs,
                         {"report_hash": "0123456789abcdef0123"})

    def test_report_url_only_after_final_save(self):
        live = SimpleNamespace(hash="h", report_url=lambda: "link",
                               upload=lambda *args: None)

        class Live(progress.LiveStore):
            def prepare(self):
                self.live = live
                return live.hash

        self.assertEqual(self._run_all(Live(self.images)).report_url(),
                         "link")

        def fail(name, *args):
            if name == "state.json":
                raise OSError("no connection")

        live.upload = fail
        self.assertIsNone(self._run_all(Live(self.images)).report_url())
        # A folder on the disk has no page to link to.
        self.assertIsNone(self._run_all(
            progress.LocalStore(self.folder / "store")).report_url())

    def test_thumbnail_names_are_cleaned(self):
        """Nazwy miniatur tylko z A-Z a-z 0-9 . _ - (jak LiveReport), bez
        kolizji."""
        ok, data = cv2.imencode(".jpg", np.full((40, 30, 3), 90, np.uint8))
        for name in ("my photo (1).jpg", "my_photo_1_.jpg"):
            (self.input_dir / name).write_bytes(data.tobytes())
        reporter = progress.Reporter(progress.LocalStore(self.folder / "s"),
                                     "run", self.input_dir, self.config)
        first = reporter._thumbnail("my photo (1).jpg")
        second = reporter._thumbnail("my_photo_1_.jpg")    # ta sama nazwa
        reporter.close()
        self.assertEqual(first["file"], "img/my_photo_1_.jpg")
        self.assertNotEqual(second["file"], first["file"])
        self.assertRegex(second["file"], r"^img/[A-Za-z0-9._-]+\.jpg$")
        self.assertTrue((self.folder / "s" / "run" / second["file"])
                        .is_file())

    def test_prediction_counter_only_with_active_reporter(self):
        calls = []
        model = SimpleNamespace(predict=lambda *a, **k: "result")
        module = SimpleNamespace(load_model=lambda: model)
        progress.count_predictions(module)
        progress.count_predictions(module)          # raz na proces
        self.assertEqual(module.load_model().predict(), "result")
        progress._ACTIVE = SimpleNamespace(
            photo_detected=lambda: calls.append(1))
        module.load_model().predict()
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
