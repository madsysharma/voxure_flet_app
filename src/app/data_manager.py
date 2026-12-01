"""
data_manager.py — persistent storage for profiles and the progress journal.

Fixes vs. the previous version:
  * Data lives in a writable app-data directory (``FLET_APP_STORAGE_DATA`` when
    Flet provides it, otherwise ``src/storage/data``) instead of inside the
    source/app bundle, which is read-only once the app is packaged.  Existing
    ``src/users.json`` / ``src/journal.json`` are migrated on first run.
  * Empty or corrupt JSON files (the repo ships a 0-byte ``journal.json``)
    no longer crash every screen that reads them.
  * Writes are atomic (temp file + replace) and serialised with a lock, since
    the analysis pipeline saves from a worker thread.
  * Profiles get a stable ``id`` so two users with the same name no longer
    share a journal; journal entries reference ``user_id`` (legacy entries
    that only carry ``user`` = name are still matched).
  * The lru_cache that handed out shared mutable lists is gone; callers get
    fresh deep copies.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCK = threading.RLock()


def data_dir() -> str:
    path = os.environ.get("FLET_APP_STORAGE_DATA") or os.path.join(
        _SRC_DIR, "storage", "data"
    )
    os.makedirs(path, exist_ok=True)
    return path


def temp_dir() -> str:
    path = os.environ.get("FLET_APP_STORAGE_TEMP") or os.path.join(
        _SRC_DIR, "storage", "temp"
    )
    os.makedirs(path, exist_ok=True)
    return path


def sessions_dir(user_id: str = "") -> str:
    path = os.path.join(data_dir(), "sessions", user_id or "anonymous")
    os.makedirs(path, exist_ok=True)
    return path


def models_dir() -> str:
    path = os.path.join(data_dir(), "models")
    os.makedirs(path, exist_ok=True)
    return path


def _users_file() -> str:
    return os.path.join(data_dir(), "users.json")


def _journal_file() -> str:
    return os.path.join(data_dir(), "journal.json")


# ---------------------------------------------------------------------------
# Low-level JSON helpers
# ---------------------------------------------------------------------------
def _read_list(path: str) -> List[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()
    except FileNotFoundError:
        return []
    if not raw.strip():
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Keep the unreadable file for inspection instead of overwriting it.
        backup = f"{path}.corrupt-{int(time.time())}"
        try:
            shutil.copyfile(path, backup)
        except OSError:
            pass
        print(f"[data_manager] {path} is not valid JSON; a copy was saved to {backup}")
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


def _write_list(path: str, data: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _migrate_legacy_files() -> None:
    """Copy users/journal that used to live next to the source code."""
    for name, target in (("users.json", _users_file()), ("journal.json", _journal_file())):
        legacy = os.path.join(_SRC_DIR, name)
        if not os.path.exists(target) and os.path.exists(legacy):
            data = _read_list(legacy)
            if data:
                _write_list(target, data)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------
PROFILE_DEFAULTS: Dict[str, Any] = {
    "name": "",
    "age": "",
    "singer_type": "",
    "role": "",
    "genres_practiced": [],
    "genres_learn": [],
    "goals": "",
    "progress": "",
    "journal_enabled": True,
    "settings": {"narration": False, "sung_demo": False},
}


def _normalise_user(user: Dict[str, Any]) -> Dict[str, Any]:
    u = copy.deepcopy(PROFILE_DEFAULTS)
    u.update(user)
    if not u.get("id"):
        u["id"] = uuid.uuid4().hex
    # Older profiles stored progress as a list and the journal inline.
    if isinstance(u.get("progress"), list):
        u["progress"] = "; ".join(str(p) for p in u["progress"])
    u.pop("journal", None)
    for key in ("genres_practiced", "genres_learn"):
        if isinstance(u.get(key), str):
            u[key] = [g.strip() for g in u[key].split(",") if g.strip()]
    if not isinstance(u.get("settings"), dict):
        u["settings"] = copy.deepcopy(PROFILE_DEFAULTS["settings"])
    return u


def load_users() -> List[Dict[str, Any]]:
    with _LOCK:
        _migrate_legacy_files()
        raw = _read_list(_users_file())
        users = [_normalise_user(u) for u in raw]
        if any(not r.get("id") for r in raw):
            _write_list(_users_file(), users)  # persist newly assigned ids
        return copy.deepcopy(users)


def save_users(users: List[Dict[str, Any]]) -> None:
    with _LOCK:
        _write_list(_users_file(), [_normalise_user(u) for u in users])


def get_user(user_id: str) -> Optional[Dict[str, Any]]:
    for u in load_users():
        if u["id"] == user_id:
            return u
    return None


def name_taken(name: str, exclude_id: Optional[str] = None) -> bool:
    key = name.strip().casefold()
    return any(
        u["name"].strip().casefold() == key and u["id"] != exclude_id
        for u in load_users()
    )


def create_user(profile: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        users = load_users()
        user = _normalise_user({**profile, "id": uuid.uuid4().hex})
        user["created"] = time.strftime("%Y-%m-%d %H:%M")
        users.append(user)
        save_users(users)
        return copy.deepcopy(user)


def update_user(user_id: str, changes: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    with _LOCK:
        users = load_users()
        for i, u in enumerate(users):
            if u["id"] == user_id:
                users[i] = _normalise_user({**u, **changes, "id": user_id})
                save_users(users)
                return copy.deepcopy(users[i])
    return None


def delete_user(user_id: str) -> None:
    with _LOCK:
        users = load_users()
        target = next((u for u in users if u["id"] == user_id), None)
        save_users([u for u in users if u["id"] != user_id])
        if target:
            save_journal([e for e in load_journal() if not _entry_belongs(e, target)])


# ---------------------------------------------------------------------------
# Journal
# ---------------------------------------------------------------------------
def load_journal() -> List[Dict[str, Any]]:
    with _LOCK:
        _migrate_legacy_files()
        journal = _read_list(_journal_file())
        if any(not e.get("id") for e in journal):
            for e in journal:
                e.setdefault("id", uuid.uuid4().hex)
            _write_list(_journal_file(), journal)  # legacy entries had no id
        return copy.deepcopy(journal)


def save_journal(journal: List[Dict[str, Any]]) -> None:
    with _LOCK:
        _write_list(_journal_file(), journal)


def _entry_belongs(entry: Dict[str, Any], user: Dict[str, Any]) -> bool:
    if entry.get("user_id"):
        return entry["user_id"] == user["id"]
    return entry.get("user") == user.get("name")  # legacy entries


def journal_for(user: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Entries for ``user``, newest first."""
    entries = [e for e in load_journal() if _entry_belongs(e, user)]
    entries.sort(key=lambda e: e.get("timestamp") or e.get("date") or "", reverse=True)
    return entries


def add_journal_entry(user: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
    with _LOCK:
        journal = load_journal()
        record = {
            "id": uuid.uuid4().hex,
            "user_id": user["id"],
            "user": user.get("name", ""),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "date": time.strftime("%Y-%m-%d %H:%M"),
            **entry,
        }
        journal.append(record)
        save_journal(journal)
        return copy.deepcopy(record)


def get_journal_entry(entry_id: str) -> Optional[Dict[str, Any]]:
    for e in load_journal():
        if e.get("id") == entry_id:
            return e
    return None


def delete_journal_entry(entry_id: str) -> None:
    with _LOCK:
        save_journal([e for e in load_journal() if e.get("id") != entry_id])
