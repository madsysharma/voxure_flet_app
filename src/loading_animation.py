"""
loading_animation.py — full-window loading overlay (Flet 1.x).

Fixes vs. the previous version:
  * ``ft.Lottie`` was removed from Flet core; Lottie now lives in the optional
    ``flet-lottie`` package and is only used when it is installed and the
    animation file exists.  Otherwise a ProgressRing is shown.
  * The animation path was relative to the current working directory; it is
    now resolved from the app's assets folder.
  * Uses ``ft.Colors`` / ``ft.Alignment`` (the lowercase ``ft.colors`` and
    ``ft.alignment.center`` no longer exist).
"""

from __future__ import annotations

import os

import flet as ft

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
ANIMATION_FILE = os.path.join("animations", "loading_animation.json")

NAVY = "#1e3a5f"
GRAY_BG = "#f8f9fa"


def _spinner() -> ft.Control:
    if os.path.exists(os.path.join(_ASSETS, ANIMATION_FILE)):
        try:
            import flet_lottie as fl

            return fl.Lottie(src=ANIMATION_FILE, repeat=True, width=200, height=200)
        except ImportError:
            pass
    return ft.ProgressRing(width=72, height=72, stroke_width=5, color=NAVY)


def show_loading(page: ft.Page, message: str = "Loading…") -> ft.Container:
    """Add a blocking overlay and return it so it can be removed later."""
    overlay = ft.Container(
        content=ft.Column(
            [_spinner(), ft.Text(message, size=16, weight=ft.FontWeight.W_500, color=NAVY, text_align=ft.TextAlign.CENTER)],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
            tight=True,
        ),
        alignment=ft.Alignment.CENTER,
        expand=True,
        bgcolor=ft.Colors.with_opacity(0.6, GRAY_BG),
    )
    page.overlay.append(overlay)
    page.update()
    return overlay


def hide_loading(page: ft.Page, overlay: ft.Container) -> None:
    if overlay in page.overlay:
        page.overlay.remove(overlay)
        page.update()


class LoadingAnimation:
    """Backwards-compatible wrapper around show_loading / hide_loading."""

    def __init__(self, page: ft.Page):
        self.page = page

    def show(self, message: str = "Loading…") -> ft.Container:
        return show_loading(self.page, message)

    def hide(self, overlay: ft.Container) -> None:
        hide_loading(self.page, overlay)
