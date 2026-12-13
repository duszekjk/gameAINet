"""Non-blocking EpochSignal uploader. Standard-library only; never interrupts training."""
import json
import logging
import mimetypes
import os
import queue
import threading
import time
import urllib.request
import urllib.parse
import urllib.error
import uuid
from pathlib import Path

LOG = logging.getLogger(__name__)


class EpochSignalUploader:
    def __init__(self, base_url, project, version, token, target_epochs):
        parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("EpochSignal requires an HTTPS URL")
        safe_path = urllib.parse.quote(urllib.parse.unquote(parsed.path), safe="/%:@")
        self.base_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc.encode("idna").decode("ascii"), safe_path.rstrip("/") + "/training/api/", parsed.query, ""))
        self.identity = {"project": project, "version": version}
        self.token = token
        self.target_epochs = target_epochs
        self.pending = queue.Queue(maxsize=32)
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()
        self.heartbeat = threading.Thread(target=self._heartbeat, daemon=True)
        self.heartbeat.start()

    def _post(self, endpoint, data, images=None):
        boundary = "epochsignal-" + uuid.uuid4().hex
        body = bytearray()
        for key, value in data.items():
            body.extend(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + key + "\"\r\n\r\n" + str(value) + "\r\n").encode())
        for field, path in (images or {}).items():
            if not path or not Path(path).is_file():
                continue
            path = Path(path)
            body.extend(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + field + "\"; filename=\"" + path.name + "\"\r\nContent-Type: " + (mimetypes.guess_type(path.name)[0] or "application/octet-stream") + "\r\n\r\n").encode())
            body.extend(path.read_bytes())
            body.extend(b"\r\n")
        body.extend(("--" + boundary + "--\r\n").encode())
        # HTTP headers cannot contain arbitrary Unicode; report the field, never its secret value.
        try:
            ("Bearer " + self.token).encode("latin-1")
        except UnicodeEncodeError as exc:
            raise ValueError("EpochSignal Authorization header contains characters outside Latin-1; check the upload token") from exc
        try:
            (self.base_url + endpoint).encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("EpochSignal server URL contains an unencoded Unicode character") from exc
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=bytes(body),
            headers={"Authorization": "Bearer " + self.token,
                     "Content-Type": "multipart/form-data; boundary=" + boundary},
            method="POST")
        with urllib.request.urlopen(request, timeout=10) as response:
            response.read()
        # Successful heartbeats are routine background traffic, not user-facing events.
        # Keep epoch update confirmations and upload failure diagnostics visible.
        if endpoint == "update/":
            print(json.dumps({"kind": "info", "message": "EpochSignal: epoch update delivered successfully"}), flush=True)

    def _worker(self):
        while True:
            item = self.pending.get()
            try:
                if item is None:
                    return
                self._post(*item)
            except Exception as exc:
                detail = str(exc)
                if isinstance(exc, urllib.error.HTTPError):
                    detail = f"HTTP {exc.code}: " + exc.read(512).decode("utf-8", errors="replace")
                LOG.warning("EpochSignal upload failed (training continues): %s", detail)
                print(json.dumps({"kind": "info", "message": "EpochSignal upload failed (" + item[0] + "): " + detail}), flush=True)
            finally:
                self.pending.task_done()

    def _enqueue(self, endpoint, data, images=None):
        if self.closed.is_set():
            return
        try:
            self.pending.put_nowait((endpoint, data, images))
        except queue.Full:
            LOG.warning("EpochSignal upload queue full; dropping update")

    def _heartbeat(self):
        while not self.closed.is_set():
            self._enqueue("heartbeat/", dict(self.identity))
            self.closed.wait(60)

    def update(self, epoch, metrics, status="running", epoch_seconds=None, preview=None, plots=None, reset=False):
        data = dict(self.identity, epoch=epoch, metrics=json.dumps(metrics), status=status,
                    target_epochs=self.target_epochs)
        if epoch_seconds is not None:
            data["epoch_seconds"] = epoch_seconds
        if reset:
            data["reset"] = "true"
        images = {}
        if preview:
            images["preview"] = preview
        if plots:
            images["plots"] = plots
        self._enqueue("update/", data, images or None)

    def close(self):
        self.closed.set()
        # Flush queued updates without delaying training shutdown indefinitely.
        self.thread.join(timeout=12)
