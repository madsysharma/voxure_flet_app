"""
data_manager.py — persistent storage helpers.

Key fixes vs. original:
  1. Paths are derived from this file's location, not os.getcwd(), so the app
     works regardless of which directory it is launched from.
  2. lru_cache on load_users / load_journal returned the *same mutable list*
     to every caller — mutating it would corrupt the cache.  Now we return a
     shallow copy so callers can safely append / modify without side-effects.
  3. save_users / save_journal create parent directories if missing.
"""

import json
import os
from functools import lru_cache
from typing import List, Dict, Any

# FIX: anchor paths to the location of this file, not the CWD
_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_DATA_FILE  = os.path.join(_SRC_DIR, "users.json")
JOURNAL_DATA_FILE = os.path.join(_SRC_DIR, "journal.json")


@lru_cache(maxsize=1)
def _load_users_raw() -> List[Dict[str, Any]]:
    if not os.path.exists(USER_DATA_FILE):
        return []
    with open(USER_DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_users() -> List[Dict[str, Any]]:
    """Return a *copy* of the user list so callers cannot corrupt the cache."""
    return list(_load_users_raw())


def save_users(users: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(USER_DATA_FILE), exist_ok=True)
    with open(USER_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=4)
    # Invalidate cache
    _load_users_raw.cache_clear()


@lru_cache(maxsize=1)
def _load_journal_raw() -> List[Dict[str, Any]]:
    if not os.path.exists(JOURNAL_DATA_FILE):
        return []
    with open(JOURNAL_DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def load_journal() -> List[Dict[str, Any]]:
    """Return a *copy* of the journal list so callers cannot corrupt the cache."""
    return list(_load_journal_raw())


def save_journal(journal: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(JOURNAL_DATA_FILE), exist_ok=True)
    with open(JOURNAL_DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(journal, f, indent=4)
    _load_journal_raw.cache_clear()
