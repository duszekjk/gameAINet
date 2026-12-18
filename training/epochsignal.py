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
            try:
                item = self.pending.get(timeout=0.25)
            except queue.Empty:
                if self.closed.is_set():
                    return
                continue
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


def add_monitor_arguments(parser):
    parser.add_argument("--epochsignal-url", default=os.environ.get("EPOCHSIGNAL_URL", ""))
    parser.add_argument("--epochsignal-project", default=os.environ.get("EPOCHSIGNAL_PROJECT", "gameainet"))
    parser.add_argument("--epochsignal-version", default=os.environ.get("EPOCHSIGNAL_VERSION", ""))


def open_monitor(args, emit, start_epoch=0):
    import re
    import unicodedata
    if not args.epochsignal_url:
        return None
    token = os.environ.get("EPOCHSIGNAL_TOKEN", "")
    name = unicodedata.normalize("NFKD", Path(args.output).name).encode("ascii", "ignore").decode().lower()
    version = args.epochsignal_version or re.sub(r"[^a-z0-9]+", "-", name).strip("-") or "training"
    project = args.epochsignal_project
    try:
        if not token:
            raise ValueError("Missing upload token")
        if not all(re.fullmatch(r"[a-zA-Z0-9_-]+", v) for v in (project, version)):
            raise ValueError("Project/version must be URL-safe slugs")
        monitor = EpochSignalUploader(args.epochsignal_url, project, version, token, start_epoch + args.epochs)
        monitor.update(start_epoch, {}, status="running")
        emit("info", message=f"EpochSignal enabled: {project}/{version}")
        return monitor
    except Exception as exc:
        emit("info", message=f"EpochSignal disabled: {exc}")
        return None


def monitored_classifier(train):
    """Shared lifecycle for independent-frame classifiers, including preprocessing."""
    from functools import wraps
    @wraps(train)
    def run(args):
        monitor = open_monitor(args, _monitor_message) if args.command == "train" else None
        args.monitor = monitor
        args.reported_epoch = 0
        status = "failed"
        try:
            result = train(args)
            status = "finished"
            return result
        except KeyboardInterrupt:
            status = "stopped"
            raise
        finally:
            if monitor is not None:
                monitor.update(args.reported_epoch, {}, status=status)
                monitor.close()
    return run


def _monitor_message(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields)), flush=True)


def report_classifier_epoch(args, directory, epoch, train_loss, val_loss, accuracy, epoch_seconds, preview=None):
    args.reported_epoch = epoch
    if args.monitor is None:
        return
    plots = None
    try:
        from epochsignal_visuals import loss_plot
        plots = loss_plot(directory / "metrics.csv", directory, epoch)
    except Exception as exc:
        _monitor_message("info", message=f"EpochSignal visualization failed: {exc}")
    common = {}
    try:
        import csv
        with (directory / "common_metrics.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["epoch"]) != epoch:
                    continue
                for name in ("keyboard_mae", "temporal_keyboard_accuracy", "mouse_mae"):
                    if row.get(name):
                        common[row["phase"]+"_"+name] = float(row[name])
    except (OSError, ValueError, KeyError) as exc:
        _monitor_message("info", message=f"Common metrics unavailable: {exc}")
    args.monitor.update(epoch, {"train_loss": train_loss, "val_loss": val_loss,
                               "val_accuracy": accuracy, **common}, epoch_seconds=epoch_seconds,
                        preview=preview, plots=plots, reset=(epoch == 1))
