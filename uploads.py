"""Resumable uploads.

A client splits a file into fixed-size parts and sends each one separately.
Every part has its own place in the file, so parts can arrive in any order,
arrive twice, or arrive hours later. Progress is written to disk, which means
a phone that lost signal, or a server that restarted, carries on from the
last finished part instead of starting the file again.
"""

import json
import os
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Dict, Iterable, List, Optional

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpeg4"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg"}

MAX_FILE_BYTES = 100 * 1024 ** 3
MIN_PART_BYTES = 256 * 1024
MAX_PART_BYTES = 64 * 1024 ** 2
FREE_SPACE_MARGIN = 2 * 1024 ** 3

_ID_RE = re.compile(r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")


class UploadError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def valid_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.match(value))


class UploadStore:
    def __init__(self, root: Optional[str] = None):
        # Inside the system temp dir: the rest of the app only reads clips from there.
        self.root = root or os.path.join(tempfile.gettempdir(), "keemo_uploads")
        os.makedirs(self.root, exist_ok=True)
        self._lock = threading.Lock()
        self._items: Dict[str, Dict[str, Any]] = {}
        self._load()

    # ── persistence ──────────────────────────────────────────────────────────
    def _meta_path(self, upload_id: str) -> str:
        return os.path.join(self.root, f"{upload_id}.json")

    def _save(self, item: Dict[str, Any]) -> None:
        tmp = self._meta_path(item["id"]) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({**item, "received": sorted(item["received"])}, f)
        os.replace(tmp, self._meta_path(item["id"]))

    def _load(self) -> None:
        for name in os.listdir(self.root):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.root, name), encoding="utf-8") as f:
                    item = json.load(f)
                if os.path.exists(item["path"]):
                    item["received"] = set(item["received"])
                    self._items[item["id"]] = item
            except (OSError, ValueError, KeyError, TypeError):
                continue

    # ── api ──────────────────────────────────────────────────────────────────
    def create(self, upload_id: str, filename: str, size: int, part_size: int, owner: str) -> Dict[str, Any]:
        """Register an upload. Calling it again with the same id is harmless."""
        if not valid_id(upload_id):
            raise UploadError(400, "upload_id must be a UUID")
        if not owner:
            raise UploadError(400, "session_id is required")
        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in VIDEO_EXTS | AUDIO_EXTS:
            raise UploadError(400, f"Unsupported file type: {ext or 'none'}")
        if not 0 < size <= MAX_FILE_BYTES:
            raise UploadError(400, "Invalid file size")
        if not MIN_PART_BYTES <= part_size <= MAX_PART_BYTES:
            raise UploadError(400, "Invalid part size")
        with self._lock:
            item = self._items.get(upload_id)
            if item:
                if item["owner"] != owner or item["size"] != size or item["part_size"] != part_size:
                    raise UploadError(409, "This upload_id is already used for another file")
                return self._view(item)
            if shutil.disk_usage(self.root).free < size + FREE_SPACE_MARGIN:
                raise UploadError(507, "Not enough free disk space on the computer running the editor")
            path = os.path.join(self.root, f"{upload_id}{ext}")
            with open(path, "wb") as f:
                f.truncate(size)
            item = {
                "id": upload_id, "filename": os.path.basename(filename), "size": size,
                "part_size": part_size, "total": -(-size // part_size), "received": set(),
                "owner": owner, "path": path, "touched_at": time.time(),
            }
            self._items[upload_id] = item
            self._save(item)
            return self._view(item)

    def get(self, upload_id: str, owner: Optional[str]) -> Dict[str, Any]:
        with self._lock:
            return self._view(self._owned(upload_id, owner))

    def part_slot(self, upload_id: str, owner: Optional[str], index: int):
        """(path, offset, exact length) for one part."""
        with self._lock:
            item = self._owned(upload_id, owner)
            if not 0 <= index < item["total"]:
                raise UploadError(400, "Part number out of range")
            offset = index * item["part_size"]
            return item["path"], offset, min(item["part_size"], item["size"] - offset)

    def is_received(self, upload_id: str, index: int) -> bool:
        with self._lock:
            return index in self._items[upload_id]["received"]

    def mark(self, upload_id: str, index: int) -> Dict[str, Any]:
        with self._lock:
            item = self._items.get(upload_id)
            if not item:
                raise UploadError(404, "Upload not found")
            item["received"].add(index)
            item["touched_at"] = time.time()
            self._save(item)
            return self._view(item)

    def sweep(self, protected: Iterable[str], max_age_sec: float) -> int:
        """Delete uploads nobody has touched for a while and no job uses."""
        keep = set(protected)
        cutoff = time.time() - max_age_sec
        with self._lock:
            old = [i for i in self._items.values()
                   if i["id"] not in keep and i["path"] not in keep and i["touched_at"] < cutoff]
            for item in old:
                self._items.pop(item["id"])
        for item in old:
            for p in (item["path"], self._meta_path(item["id"])):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return len(old)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _owned(self, upload_id: str, owner: Optional[str]) -> Dict[str, Any]:
        item = self._items.get(upload_id)
        if not item or not owner or item["owner"] != owner:
            raise UploadError(404, "Upload not found")
        return item

    @staticmethod
    def _view(item: Dict[str, Any]) -> Dict[str, Any]:
        received: List[int] = sorted(item["received"])
        return {
            "upload_id": item["id"], "name": item["filename"], "size": item["size"],
            "part_size": item["part_size"], "total": item["total"], "received": received,
            "complete": len(received) == item["total"], "path": item["path"],
        }
