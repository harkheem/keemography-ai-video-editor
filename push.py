"""Phone alerts ("your video is ready") through the browser's own push service.

Keys are created on first use and stay on this computer. Alerts only carry a
short status line, never clip names or story text.
"""

import json
import logging
import os
import threading
from typing import Any, Dict, List
from urllib.parse import urlparse

_CONTACT = "https://github.com/harkheem/keemography-ai-video-editor"
# Only real browser push services, so a made-up address can't be used to make
# this server call somewhere else.
_ALLOWED_HOSTS = ("push.apple.com", "fcm.googleapis.com", "push.services.mozilla.com",
                  "notify.windows.com")
_MAX_PER_SESSION = 5
_lock = threading.Lock()


def _dir() -> str:
    d = os.getenv("PUSH_DIR")
    if not d:
        from cache import cache_dir
        d = os.path.join(cache_dir(), "push")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _key_file() -> str:
    path = os.path.join(_dir(), "vapid.pem")
    with _lock:
        if not os.path.exists(path):
            from py_vapid import Vapid02
            v = Vapid02()
            v.generate_keys()
            v.save_key(path)
            os.chmod(path, 0o600)
    return path


def public_key() -> str:
    """Key the browser needs to subscribe (base64url, no padding)."""
    from cryptography.hazmat.primitives import serialization
    from py_vapid import Vapid02, b64urlencode
    raw = Vapid02.from_file(_key_file()).public_key.public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    return b64urlencode(raw)


def allowed_endpoint(url: Any) -> bool:
    try:
        u = urlparse(url)
        host = (u.hostname or "").lower()
        return (u.scheme == "https" and u.port in (None, 443)
                and any(host == h or host.endswith("." + h) for h in _ALLOWED_HOSTS))
    except (ValueError, AttributeError, TypeError):
        return False


def _subs_path() -> str:
    return os.path.join(_dir(), "subscriptions.json")


def _read() -> Dict[str, List[dict]]:
    try:
        with open(_subs_path(), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(data: Dict[str, List[dict]]) -> None:
    tmp = _subs_path() + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, _subs_path())


def subscribe(session_id: str, sub: dict) -> None:
    keys = sub.get("keys") if isinstance(sub, dict) else None
    if (not session_id or not isinstance(keys, dict) or not keys.get("p256dh")
            or not keys.get("auth") or not allowed_endpoint(sub.get("endpoint"))):
        raise ValueError("Invalid subscription")
    clean = {"endpoint": sub["endpoint"],
             "keys": {"p256dh": str(keys["p256dh"]), "auth": str(keys["auth"])}}
    with _lock:
        data = _read()
        mine = [s for s in data.get(session_id, []) if s["endpoint"] != clean["endpoint"]]
        data[session_id] = (mine + [clean])[-_MAX_PER_SESSION:]
        _write(data)


def _send(session_id: str, job_id: str, title: str, body: str) -> None:
    from pywebpush import WebPushException, webpush
    with _lock:
        subs = list(_read().get(session_id, []))
    for sub in subs:
        try:
            webpush(sub, json.dumps({"title": title, "body": body, "job_id": job_id}),
                    vapid_private_key=_key_file(), vapid_claims={"sub": _CONTACT},
                    ttl=12 * 3600, timeout=15)
        except WebPushException as e:
            code = getattr(e.response, "status_code", None)
            if code in (404, 410):          # the phone turned alerts off
                with _lock:
                    data = _read()
                    data[session_id] = [s for s in data.get(session_id, [])
                                        if s["endpoint"] != sub["endpoint"]]
                    _write(data)
            else:
                logging.warning("[PUSH] not delivered (status %s)", code)
        except Exception as e:
            logging.warning("[PUSH] not delivered: %s", type(e).__name__)


def notify(session_id: str, job_id: str, title: str, body: str) -> None:
    """Send in the background; an alert must never hold up or fail a job."""
    if session_id:
        threading.Thread(target=_send, args=(session_id, job_id, title, body), daemon=True).start()
