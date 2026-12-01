"""
state.py — per-session state and navigation helpers.

* The selected profile is stored by id in ``page.session.store`` and re-read
  from disk, so edits made on one screen are visible on the next.
* Screens that own resources (camera, microphone, background jobs) register a
  cleanup callback; ``main.route_change`` runs them before building the next
  screen, so the camera no longer keeps running after you navigate away.
* ``go()`` navigates from any thread (Flet 1.x removed ``page.go``; its
  replacement ``page.navigate`` only works on the event loop).
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, Optional

import flet as ft

from . import data_manager

_USER_KEY = "voxure.user_id"
_CLEANUP_KEY = "voxure.cleanups"
_ENTRY_KEY = "voxure.journal_entry_id"


def current_user(page: ft.Page) -> Optional[Dict[str, Any]]:
    user_id = page.session.store.get(_USER_KEY)
    return data_manager.get_user(user_id) if user_id else None


def set_current_user(page: ft.Page, user: Optional[Dict[str, Any]]) -> None:
    if user is None:
        if page.session.store.contains_key(_USER_KEY):
            page.session.store.remove(_USER_KEY)
    else:
        page.session.store.set(_USER_KEY, user["id"])


def set_selected_entry(page: ft.Page, entry_id: str) -> None:
    page.session.store.set(_ENTRY_KEY, entry_id)


def selected_entry_id(page: ft.Page) -> Optional[str]:
    return page.session.store.get(_ENTRY_KEY)


def register_cleanup(page: ft.Page, key: str, fn: Callable[[], Any]) -> None:
    cleanups = page.session.store.get(_CLEANUP_KEY) or {}
    cleanups[key] = fn
    page.session.store.set(_CLEANUP_KEY, cleanups)


def unregister_cleanup(page: ft.Page, key: str) -> None:
    cleanups = page.session.store.get(_CLEANUP_KEY) or {}
    cleanups.pop(key, None)
    page.session.store.set(_CLEANUP_KEY, cleanups)


def run_cleanups(page: ft.Page) -> None:
    cleanups = page.session.store.get(_CLEANUP_KEY) or {}
    page.session.store.set(_CLEANUP_KEY, {})
    for fn in cleanups.values():
        try:
            fn()
        except Exception as exc:  # cleanup must never block navigation
            print(f"[state] cleanup failed: {exc}")


def go(page: ft.Page, route: str) -> None:
    """Navigate to ``route`` from an event handler or a worker thread."""
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is page.loop:
        page.navigate(route)
    else:
        page.run_task(page.push_route, route)
