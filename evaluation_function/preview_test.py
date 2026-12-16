import os
import threading
import time
import unittest
from unittest import mock

from . import progress
from .inputs import report_hash
from .live_report.live_report import LiveReport, LiveReportError
from .preview import Params, preview_function

BUCKET = "https://bucket.s3.eu-west-2.amazonaws.com"


def _photos(count):
    return [{"url": f"https://example.com/{i}.jpg", "name": f"{i}.jpg"}
            for i in range(count)]


def _feedback(response):
    return preview_function(response, Params())["preview"]["feedback"]


class TestPreviewFunction(unittest.TestCase):

    def setUp(self):
        env = mock.patch.dict(os.environ, {
            "S3_BUCKET_URI": "", "EDUVISION_LIVE_LOCAL": "",
            "EDUVISION_PROGRESS_DIR": "", "EDUVISION_LIVE": "1"})
        env.start()
        self.addCleanup(env.stop)

    def test_no_photos(self):
        result = preview_function("", Params())
        self.assertIn("preview", result)
        self.assertEqual(result["preview"]["feedback"], "No photos yet.")

    def test_counts_photos(self):
        self.assertEqual(_feedback(_photos(5)), "5 photos ready to submit.")

    def test_few_photos(self):
        text = _feedback("https://example.com/a.jpg")
        self.assertIn("1 photo uploaded", text)
        self.assertIn("recommended", text)


class TestReportLink(unittest.TestCase):
    """The link to the live report: shown only when it will work."""

    def setUp(self):
        env = mock.patch.dict(os.environ, {
            "S3_BUCKET_URI": BUCKET, "EDUVISION_LIVE_LOCAL": "",
            "EDUVISION_PROGRESS_DIR": "", "EDUVISION_LIVE": "1",
            "EDUVISION_LIVE_ROOT": "eduvision/gearbox-live"})
        env.start()
        self.addCleanup(env.stop)
        LiveReport._published.clear()
        self.addCleanup(LiveReport._published.clear)
        sync = mock.patch("evaluation_function.live_report.live_report."
                          "_sync_report")
        self.sync = sync.start()
        self.addCleanup(sync.stop)

    def test_link_leads_to_the_folder_of_the_analysis(self):
        with mock.patch("requests.get", side_effect=AssertionError):
            text = _feedback(_photos(4))
        self.assertIn(f"]({BUCKET}/eduvision/gearbox-live/report.html?hash="
                      f"{report_hash(_photos(4))})", text)
        self.assertIn("After you submit", text)
        self.assertIn("4 photos ready", text)

    def test_link_changes_with_photos(self):
        self.assertNotEqual(progress.report_link(_photos(4)),
                            progress.report_link(_photos(5)))

    def test_no_link_without_photos(self):
        self.assertEqual(_feedback([]), "No photos yet.")
        self.sync.assert_not_called()

    def test_no_link_when_turned_off(self):
        for change in ({"EDUVISION_LIVE": "0"}, {"S3_BUCKET_URI": ""},
                       {"EDUVISION_PROGRESS_DIR": "x"}):
            with mock.patch.dict(os.environ, change):
                self.assertEqual(_feedback(_photos(4)),
                                 "4 photos ready to submit.")

    def test_no_link_when_storage_fails(self):
        self.sync.side_effect = LiveReportError("HTTP 403")
        self.assertEqual(_feedback(_photos(4)), "4 photos ready to submit.")
        self.sync.side_effect = None            # works again -> link is back
        self.assertIn("report.html?hash=", _feedback(_photos(4)))

    def test_slow_storage_does_not_block_the_preview(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.sync.side_effect = lambda store: gate.wait(30)
        started = time.time()
        with mock.patch.object(progress, "LINK_TIMEOUT_S", 0.2):
            self.assertEqual(_feedback(_photos(4)),
                             "4 photos ready to submit.")
        self.assertLess(time.time() - started, 5)
