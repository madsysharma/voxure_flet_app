"""
analysis_panel.py — performance-details form + background analysis runner.

Used by both the live-recording and the pre-recorded screens.

Fixes vs. the previous upload dialog:
  * The critique ran synchronously inside the click handler, freezing the
    whole window for minutes (Flet 1.x runs sync handlers on the event loop).
    It now runs in a worker thread with a progress bar and a Cancel button.
  * Results are saved to the user's progress journal (if enabled) instead of
    a stray performances.json in the working directory.
  * After the critique the user can return home, as in the app flow.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable, Dict, List, Optional

import flet as ft

from . import data_manager, results_view, state, ui
from .user_onboarding import GENRES

_RUN_LOCK = threading.Lock()  # one heavy analysis at a time per app process


class DetailsForm:
    """Song, genre, lyrics and the singer's own notes for one performance."""

    def __init__(self, user: Dict[str, Any]):
        preferred = list(dict.fromkeys([*user.get("genres_practiced", []), *user.get("genres_learn", []), *GENRES]))
        self.song = ui.text_field("Song title", max_length=80)
        self.genre = ui.dropdown(
            "Genre of this performance",
            [(g, g) for g in preferred],
            value=(user.get("genres_practiced") or [None])[0],
            expand=True,
        )
        self.lyrics = ui.text_field("Lyrics (optional)", multiline=True, min_lines=3, max_lines=8)
        self.description = ui.text_field(
            "How did it feel? (optional)",
            multiline=True,
            min_lines=2,
            max_lines=5,
            hint_text="e.g. ran out of breath in the bridge, throat felt tight on the high notes",
        )
        # ResponsiveRow, not Row(wrap=True): expanded children are not allowed
        # inside a wrapping row and render as an error box.
        self.control = ft.Column(
            [
                ft.ResponsiveRow(
                    [ft.Container(self.song, col={"xs": 12, "md": 7}),
                     ft.Container(self.genre, col={"xs": 12, "md": 5})],
                    spacing=16,
                    run_spacing=8,
                ),
                self.lyrics,
                self.description,
            ],
            spacing=14,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
        )

    def values(self) -> Dict[str, str]:
        return {
            "song": (self.song.value or "").strip(),
            "genre": self.genre.value or "",
            "lyrics": (self.lyrics.value or "").strip(),
            "description": (self.description.value or "").strip(),
        }


class AnalysisPanel:
    """Progress + results area; ``run()`` starts the pipeline in a worker thread."""

    def __init__(self, page: ft.Page, user: Dict[str, Any], on_reset: Optional[Callable[[], None]] = None):
        self.page = page
        self.user = user
        self.on_reset = on_reset
        self._cancel = threading.Event()
        self.status = ui.text("", color=ui.TEXT_LIGHT, size=ui.SIZE_SMALL)
        self.bar = ft.ProgressBar(value=0, color=ui.NAVY, bgcolor=ui.LIGHT_LAVENDER, bar_height=6, border_radius=0)
        self.cancel_btn = ui.outline_button("Cancel", self._on_cancel, icon=ft.Icons.CLOSE, color=ui.TEXT_LIGHT)
        self.progress_box = ui.card(
            ft.Column(
                [
                    ui.subheading("Analysing your performance"),
                    self.bar,
                    self.status,
                    ui.text(
                        "The first analysis downloads the pose and language models, so it can take a few minutes.",
                        size=ui.SIZE_SMALL,
                        color=ui.TEXT_LIGHT,
                        italic=True,
                    ),
                    self.cancel_btn,
                ],
                spacing=12,
            ),
            padding=24,
        )
        self.progress_box.visible = False
        self.results = ft.Column(spacing=20, visible=False, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        self.control = ft.Column([self.progress_box, self.results], spacing=20,
                                 horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    # -- UI helpers (always called on the event loop) --------------------------
    def _set_progress(self, fraction: float, message: str) -> None:
        self.bar.value = max(0.0, min(1.0, fraction))
        self.status.value = message
        ui.safe_update(self.bar, self.status)

    def _on_cancel(self, _=None) -> None:
        self._cancel.set()
        self.status.value = "Cancelling after the current step…"
        ui.safe_update(self.status)

    @property
    def running(self) -> bool:
        return _RUN_LOCK.locked()

    # -- public ---------------------------------------------------------------
    def run(self, video_path: str, details: Dict[str, str], source: str, audio_path: Optional[str] = None,
            on_finished: Optional[Callable[[bool], None]] = None) -> bool:
        if not _RUN_LOCK.acquire(blocking=False):
            ui.show_message(self.page, "Another analysis is still running. Please wait for it to finish.", error=True)
            return False
        self._cancel.clear()
        self.results.visible = False
        self.results.controls = []
        self.progress_box.visible = True
        self._set_progress(0, "Starting…")
        ui.safe_update(self.control)

        user = data_manager.get_user(self.user["id"]) or self.user
        history = data_manager.journal_for(user)
        options = dict(user.get("settings") or {})
        page = self.page

        def report(fraction: float, message: str) -> None:
            ui.call_on_ui(page, self._set_progress, fraction, message)

        def worker() -> None:
            ok = False
            try:
                report(0.01, "Loading analysis models…")
                import vocal_coaching_rag as rag  # heavy (torch); imported off the UI thread

                result = rag.analyze_performance(
                    video_path,
                    user=user,
                    details={**details, "source": source},
                    history=history,
                    audio_path=audio_path,
                    options=options,
                    progress=report,
                    cancelled=self._cancel.is_set,
                )
                if user.get("journal_enabled", True):
                    entry = data_manager.add_journal_entry(user, result)
                    saved = True
                else:
                    entry = {**result, "date": "", "id": ""}
                    saved = False
                ui.call_on_ui(page, self._show_results, entry, saved)
                ok = True
            except Exception as exc:  # includes rag.Cancelled
                cancelled = exc.__class__.__name__ == "Cancelled"
                if not cancelled:
                    traceback.print_exc()
                ui.call_on_ui(page, self._show_error, "Analysis cancelled." if cancelled else str(exc), cancelled)
            finally:
                _RUN_LOCK.release()
                if on_finished:
                    ui.call_on_ui(page, on_finished, ok)

        threading.Thread(target=worker, name="voxure-analysis", daemon=True).start()
        return True

    # -- results ----------------------------------------------------------------
    def _show_results(self, entry: Dict[str, Any], saved: bool) -> None:
        self.progress_box.visible = False
        actions: List[ft.Control] = [
            ui.primary_button("Back to home", lambda e: state.go(self.page, "/home"), icon=ft.Icons.HOME),
        ]
        if saved:
            actions.append(ui.outline_button("Open journal", lambda e: state.go(self.page, "/journal"), icon=ft.Icons.AUTO_GRAPH))
        if self.on_reset:
            actions.append(ui.outline_button("Analyse another take", lambda e: self.on_reset(), icon=ft.Icons.REPLAY))
        self.results.controls = [
            *results_view.build_results(entry),
            ui.text("Saved to your progress journal." if saved else "Your journal is off, so this session was not saved.",
                    size=ui.SIZE_SMALL, color=ui.SUCCESS if saved else ui.TEXT_LIGHT),
            ft.Row(actions, wrap=True, spacing=16),
        ]
        self.results.visible = True
        ui.safe_update(self.control)
        ui.show_message(self.page, "Your critique is ready.")

    def _show_error(self, message: str, cancelled: bool) -> None:
        self.progress_box.visible = False
        self.results.controls = [
            ui.card(
                ft.Column(
                    [
                        ft.Row(
                            [ft.Icon(ft.Icons.INFO_OUTLINE if cancelled else ft.Icons.ERROR_OUTLINE,
                                     color=ui.TEXT_LIGHT if cancelled else ui.ERROR),
                             ui.text("Analysis cancelled" if cancelled else "We couldn't analyse this performance",
                                     weight=ft.FontWeight.W_600)],
                        ),
                        *([] if cancelled else [ui.text(message, size=ui.SIZE_SMALL, selectable=True)]),
                        *([ui.outline_button("Try again", lambda e: self.on_reset(), icon=ft.Icons.REPLAY)] if self.on_reset else []),
                    ],
                    spacing=10,
                ),
                padding=24,
            )
        ]
        self.results.visible = True
        ui.safe_update(self.control)
