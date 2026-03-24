"""
loading_animation.py — overlay-based loading indicator.

Key fixes vs. original:
  1. ft.Lottie `animate` param does not exist in Flet 0.24+; removed.
  2. page.add() / page.remove() conflict with the view-based routing system.
     The overlay is used instead (consistent with how FilePicker works).
  3. Added a graceful fallback when the .lottie file is missing: shows a
     ProgressRing spinner so the UI never breaks.
  4. hide_loading no longer creates a second LoadingAnimation instance
     (which had a different overlay reference).
"""

import os
import flet as ft


class LoadingAnimation:
    def __init__(self, page: ft.Page):
        self.page = page
        self._animation_path = os.path.join(
            os.getcwd(), "storage", "animations", "loading_animation.lottie"
        )

    def _build_content(self, message: str) -> ft.Control:
        """Return a spinner widget, using Lottie if the file exists."""
        if os.path.exists(self._animation_path):
            # FIX: removed the non-existent `animate` parameter
            spinner: ft.Control = ft.Lottie(
                src=self._animation_path,
                repeat=True,
                reverse=False,
                width=200,
                height=200,
            )
        else:
            # Fallback: standard Flet progress ring
            spinner = ft.ProgressRing(width=80, height=80, color="#1e3a5f")

        return ft.Container(
            content=ft.Column(
                [
                    spinner,
                    ft.Text(
                        message,
                        size=16,
                        weight=ft.FontWeight.W_500,
                        color="#1e3a5f",
                        text_align=ft.TextAlign.CENTER,
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                alignment=ft.MainAxisAlignment.CENTER,
            ),
            alignment=ft.alignment.center,
            expand=True,
            bgcolor=ft.colors.with_opacity(0.55, "#f8f9fa"),
        )

    def show(self, message: str = "Loading…") -> ft.Container:
        """Add a loading overlay and return the container so it can be hidden."""
        # FIX: use page.overlay instead of page.add() to avoid breaking views
        container = self._build_content(message)
        self.page.overlay.append(container)
        self.page.update()
        return container

    def hide(self, container: ft.Container) -> None:
        """Remove the loading overlay."""
        # FIX: remove from overlay, not from page controls
        if container in self.page.overlay:
            self.page.overlay.remove(container)
            self.page.update()


def show_loading(page: ft.Page, message: str = "Loading…") -> ft.Container:
    return LoadingAnimation(page).show(message)


def hide_loading(page: ft.Page, container: ft.Container) -> None:
    # FIX: reuse the same approach without creating a detached instance
    if container in page.overlay:
        page.overlay.remove(container)
        page.update()
