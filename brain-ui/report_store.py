# Contact dan@danbroz.com to arrange sharing under a different license.
# SPDX-License-Identifier: GPL-3.0-only
"""Durable, immutable report storage for local and Cloud Run deployments.

Cloud Storage is used when BRAIN_REPORT_BUCKET is configured. Its client uses
the runtime's application default credentials and is created only on first use.
Local reports use BRAIN_REPORT_DIR, or ~/.cache/neuroworkbench/reports.
"""
import base64
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import re
import tempfile
import threading


_REPORT_ID = re.compile(r"[A-Za-z0-9_-]{24}")
_DEFAULT_DIRECTORY = Path.home() / ".cache" / "neuroworkbench" / "reports"


class ReportStoreError(RuntimeError):
    """The configured store could not save or read a report."""


def _valid_id(run_id):
    return isinstance(run_id, str) and _REPORT_ID.fullmatch(run_id) is not None


def _cloud_sdk():
    # Local use does not need the cloud dependency, credentials, or network.
    from google.api_core.exceptions import NotFound
    from google.cloud import storage
    from google.cloud.storage.retry import DEFAULT_RETRY
    return storage, NotFound, DEFAULT_RETRY.with_deadline(20)


class ReportStore:
    def __init__(self, *, bucket_name=None, directory=None):
        self.bucket_name = bucket_name
        self.directory = Path(directory or _DEFAULT_DIRECTORY).expanduser()
        self._bucket = None
        self._not_found = None
        self._retry = None
        self._client_lock = threading.Lock()

    def _cloud_blob(self, run_id):
        if self._bucket is None:
            with self._client_lock:
                if self._bucket is None:
                    storage, not_found, retry = _cloud_sdk()
                    bucket = storage.Client().bucket(self.bucket_name)
                    self._not_found = not_found
                    self._retry = retry
                    self._bucket = bucket
        return self._bucket.blob(f"reports/{run_id}.json")

    def save_report(self, result):
        """Create a report once; an existing ID is never overwritten."""
        try:
            if not isinstance(result, dict) or not _valid_id(result.get("id")):
                raise ValueError("Invalid report ID.")
            run_id = result["id"]
            if "source_bundle" in result:
                # Keep one immutable JSON object per run. Compress the several
                # megabytes of repetitive source only for storage; downloads
                # recover the original bundle with byte-exact UTF-8 listings.
                result = result.copy()
                source = json.dumps(result.pop("source_bundle"), ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode("utf-8")
                compressed = gzip.compress(source, compresslevel=3, mtime=0)
                result["source_bundle_gzip_base64"] = base64.b64encode(compressed).decode("ascii")
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if self.bucket_name:
                self._cloud_blob(run_id).upload_from_string(
                    payload, content_type="application/json", if_generation_match=0,
                    timeout=20, retry=self._retry,
                )
            else:
                self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                # Publish the complete file atomically. link() also rejects an
                # existing destination, preserving immutable creation locally.
                temporary_path = None
                try:
                    with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".report-",
                                                     delete=False) as temporary:
                        temporary_path = Path(temporary.name)
                        temporary.write(payload)
                        temporary.flush()
                        os.fsync(temporary.fileno())
                    os.link(temporary_path, self.directory / f"{run_id}.json")
                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)
        except Exception as exc:
            raise ReportStoreError("Report could not be saved.") from exc

    def load_report(self, run_id):
        """Read exactly one opaque ID; missing or invalid IDs return None."""
        if not _valid_id(run_id):
            return None
        try:
            if self.bucket_name:
                blob = self._cloud_blob(run_id)
                try:
                    payload = blob.download_as_bytes(timeout=20, retry=self._retry)
                except self._not_found:
                    return None
            else:
                try:
                    payload = (self.directory / f"{run_id}.json").read_bytes()
                except FileNotFoundError:
                    return None
            result = json.loads(payload)
            if not isinstance(result, dict) or result.get("id") != run_id:
                raise ValueError("Stored report has an invalid ID.")
            if "source_bundle_gzip_base64" in result:
                compressed = base64.b64decode(result.pop("source_bundle_gzip_base64"), validate=True)
                result["source_bundle"] = json.loads(gzip.decompress(compressed))
            return result
        except Exception as exc:
            raise ReportStoreError("Report could not be loaded.") from exc


@lru_cache(maxsize=1)
def _configured_store(bucket_name, directory):
    return ReportStore(bucket_name=bucket_name or None, directory=directory or None)


def _store():
    return _configured_store(os.environ.get("BRAIN_REPORT_BUCKET", ""),
                             os.environ.get("BRAIN_REPORT_DIR", ""))


def save_report(result):
    _store().save_report(result)


def load_report(run_id):
    return _store().load_report(run_id)
