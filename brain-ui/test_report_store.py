# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Persistence and failure checks without accessing any cloud account."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from google.api_core.retry import Retry

import report_store
from report_store import ReportStore, ReportStoreError


REPORT_ID = "Ab_-01234567890123456789"
OTHER_ID = "012345678901234567890123"


class FakeNotFound(Exception):
    pass


class FakePreconditionFailed(Exception):
    pass


class ReportStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "reports"
        self.report = {"id": REPORT_ID, "model": "Test model", "parameters": {"input": 0.5},
                       "chapter": {"title": "A chapter with Unicode: α"}}

    def cloud_store(self):
        sdk = Mock()
        client = sdk.Client.return_value
        bucket = client.bucket.return_value
        blob = bucket.blob.return_value
        retry = Retry().with_deadline(20)
        patcher = patch("report_store._cloud_sdk", return_value=(sdk, FakeNotFound, retry))
        patcher.start()
        self.addCleanup(patcher.stop)
        return ReportStore(bucket_name="private-reports"), sdk, bucket, blob

    def test_local_report_survives_new_store_and_new_process(self):
        first = ReportStore(directory=self.directory)
        first.save_report(self.report)
        self.assertEqual(ReportStore(directory=self.directory).load_report(REPORT_ID), self.report)
        env = dict(os.environ, BRAIN_REPORT_BUCKET="", BRAIN_REPORT_DIR=str(self.directory))
        script = "import json, report_store; print(json.dumps(report_store.load_report(" + repr(REPORT_ID) + ")))"
        process = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parent,
                                 env=env, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(process.stdout), self.report)
        self.assertEqual((self.directory / f"{REPORT_ID}.json").stat().st_mode & 0o777, 0o600)

    def test_source_bundle_is_compressed_at_rest_and_decodes_in_fresh_store(self):
        listing = "print('α')\r\n" * 500
        bundle = {"status": "captured", "files": [{"content": listing}], "unavailable": []}
        report = {**self.report, "source_bundle": bundle}
        ReportStore(directory=self.directory).save_report(report)
        stored = (self.directory / f"{REPORT_ID}.json").read_bytes()
        self.assertLess(len(stored), len(listing.encode("utf-8")))
        self.assertIn("source_bundle_gzip_base64", json.loads(stored))
        self.assertEqual(ReportStore(directory=self.directory).load_report(REPORT_ID), report)
        self.assertEqual(report["source_bundle"]["files"][0]["content"], listing)

        store, _, _, blob = self.cloud_store()
        store.save_report(report)
        payload = blob.upload_from_string.call_args.args[0]
        self.assertEqual(json.loads(payload), json.loads(stored))
        blob.download_as_bytes.return_value = payload
        self.assertEqual(store.load_report(REPORT_ID), report)

    def test_local_report_cannot_be_overwritten(self):
        store = ReportStore(directory=self.directory)
        store.save_report(self.report)
        with self.assertRaises(ReportStoreError) as raised:
            store.save_report({**self.report, "model": "Replacement"})
        self.assertIsInstance(raised.exception.__cause__, FileExistsError)
        self.assertEqual(store.load_report(REPORT_ID), self.report)
        self.assertEqual(list(self.directory.iterdir()), [self.directory / f"{REPORT_ID}.json"])

    def test_unknown_and_invalid_ids_never_access_cloud(self):
        with patch("report_store._cloud_sdk") as sdk:
            store = ReportStore(bucket_name="private-reports")
            for invalid in ("../../etc/passwd", "a" * 23, "a" * 25, "a" * 23 + "\n", None, 12):
                with self.subTest(invalid=invalid):
                    self.assertIsNone(store.load_report(invalid))
            sdk.assert_not_called()
        self.assertIsNone(ReportStore(directory=self.directory).load_report(OTHER_ID))

    def test_local_corruption_and_write_failure_are_store_errors(self):
        store = ReportStore(directory=self.directory)
        store.save_report(self.report)
        path = self.directory / f"{REPORT_ID}.json"
        for corrupt in ("not JSON", json.dumps({"id": OTHER_ID}), "[]"):
            path.write_text(corrupt)
            with self.assertRaises(ReportStoreError):
                store.load_report(REPORT_ID)
        with patch("report_store.os.link", side_effect=PermissionError("private path")):
            with self.assertRaises(ReportStoreError) as raised:
                store.save_report({**self.report, "id": OTHER_ID})
        self.assertNotIn("private path", str(raised.exception))
        self.assertFalse(any(p.name.startswith(".report-") for p in self.directory.iterdir()))

    def test_cloud_lazy_client_and_immutable_create(self):
        store, sdk, bucket, blob = self.cloud_store()
        sdk.Client.assert_not_called()
        store.save_report(self.report)
        args, kwargs = blob.upload_from_string.call_args
        self.assertEqual(json.loads(args[0]), self.report)
        self.assertEqual(kwargs["if_generation_match"], 0)
        self.assertEqual(kwargs["content_type"], "application/json")
        self.assertEqual(kwargs["timeout"], 20)
        self.assertEqual(kwargs["retry"].timeout, 20)
        bucket.blob.assert_called_with(f"reports/{REPORT_ID}.json")
        blob.download_as_bytes.return_value = args[0]
        self.assertEqual(store.load_report(REPORT_ID), self.report)
        self.assertEqual(blob.download_as_bytes.call_args.kwargs["timeout"], 20)
        self.assertEqual(blob.download_as_bytes.call_args.kwargs["retry"].timeout, 20)
        sdk.Client.assert_called_once_with()
        sdk.Client.return_value.bucket.assert_called_once_with("private-reports")
        bucket.list_blobs.assert_not_called()
        blob.make_public.assert_not_called()

    def test_cloud_missing_report_returns_none(self):
        store, _, _, blob = self.cloud_store()
        blob.download_as_bytes.side_effect = FakeNotFound("missing")
        self.assertIsNone(store.load_report(OTHER_ID))

    def test_cloud_permission_upload_and_precondition_failures_propagate(self):
        store, _, _, blob = self.cloud_store()
        for failure in (PermissionError("private bucket"), FakePreconditionFailed("exists")):
            with self.subTest(failure=type(failure).__name__):
                blob.upload_from_string.side_effect = failure
                with self.assertRaises(ReportStoreError) as raised:
                    store.save_report(self.report)
                self.assertIs(raised.exception.__cause__, failure)
                self.assertEqual(str(raised.exception), "Report could not be saved.")
                self.assertEqual(blob.upload_from_string.call_args.kwargs["if_generation_match"], 0)

    def test_cloud_read_error_is_not_treated_as_missing(self):
        store, _, _, blob = self.cloud_store()
        failure = PermissionError("private bucket")
        blob.download_as_bytes.side_effect = failure
        with self.assertRaises(ReportStoreError) as raised:
            store.load_report(REPORT_ID)
        self.assertIs(raised.exception.__cause__, failure)
        self.assertEqual(str(raised.exception), "Report could not be loaded.")

    def test_module_helpers_honor_environment_without_cloud_dependency(self):
        with patch.dict(os.environ, {"BRAIN_REPORT_DIR": str(self.directory), "BRAIN_REPORT_BUCKET": ""}), \
                patch("report_store._cloud_sdk") as sdk:
            report_store.save_report(self.report)
            report_store._configured_store.cache_clear()
            self.assertEqual(report_store.load_report(REPORT_ID), self.report)
            sdk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
