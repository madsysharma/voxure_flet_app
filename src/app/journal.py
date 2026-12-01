"""
journal.py — the progress journal.

Fixes vs. the previous version:
  * Reading the shipped 0-byte journal.json raised JSONDecodeError and broke
    the screen; data_manager now tolerates empty/corrupt files.
  * Analysis results are actually written to the journal (they used to go to
    performances.json), keyed by profile id rather than by name.
  * "Track your performance journey over time": a trend view per score and
    per vocal quality sits above the session list.
  * Redirects use the router instead of a threading.Timer calling page.go().
  * Entries can be deleted, and the journal respects the profile's opt-in.
"""

from __future__ import annotations

from typing import Any, Dict, List

import flet as ft

import knowledge_base as kb

from . import data_manager, results_view, state, ui


def create_journal_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    entries = data_manager.journal_for(user)

    def open_entry(entry: Dict[str, Any]) -> None:
        state.set_selected_entry(page, entry["id"])
        state.go(page, "/journal/entry")

    body: List[ft.Control] = [
        ui.section_header("Progress journal", f"{user['name']}'s coaching sessions, newest first."),
    ]
    if not user.get("journal_enabled", True):
        def enable(_):
            data_manager.update_user(user["id"], {"journal_enabled": True})
            ui.show_message(page, "Progress journal turned on.")
            state.go(page, "/journal?on=1")

        body.append(
            ui.card(
                ft.Row(
                    [ui.text("Your journal is off, so new sessions aren't saved.", expand=True),
                     ui.outline_button("Turn on", enable)],
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                ),
                padding=20,
                bgcolor=ui.GRAY_BG,
            )
        )

    if not entries:
        body.append(
            ui.empty_state(
                ft.Icons.MENU_BOOK,
                "No sessions yet. Complete a coaching session and it will appear here.",
                ui.primary_button("Start a session", lambda e: state.go(page, "/coaching"), icon=ft.Icons.RECORD_VOICE_OVER),
            )
        )
        return ui.scaffold("/journal", body, title="Journal")

    charts = [
        results_view.trend_chart(entries, key, label)
        for key, label in (
            ("overall", "Overall"), ("vocal", "Vocal"), ("posture", "Posture"),
            *[(q, kb.QUALITY_LABELS[q]) for q in kb.VOCAL_QUALITIES],
        )
    ]
    charts = [c for c in charts if c is not None]
    if charts:
        body += [
            ui.subheading("Your trends"),
            ft.ResponsiveRow(charts, spacing=24, run_spacing=24),
        ]

    body.append(ui.subheading(f"Sessions ({len(entries)})"))
    body.append(
        ft.Column(
            [ui.card(results_view.entry_summary(e), on_click=lambda ev, e=e: open_entry(e), padding=20) for e in entries],
            spacing=12,
        )
    )
    return ui.scaffold("/journal", body, title="Journal")


def create_journal_entry_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    entry_id = state.selected_entry_id(page)
    entry = data_manager.get_journal_entry(entry_id) if entry_id else None
    if entry is None or entry not in data_manager.journal_for(user):
        body = [
            ui.section_header("Entry not found", "It may have been deleted."),
            ui.outline_button("Back to journal", lambda e: state.go(page, "/journal")),
        ]
        return ui.scaffold("/journal/entry", body, title="Journal")

    def confirm_delete(_):
        def do_delete(_):
            page.pop_dialog()
            data_manager.delete_journal_entry(entry["id"])
            ui.show_message(page, "Session deleted.")
            state.go(page, "/journal")

        page.show_dialog(
            ft.AlertDialog(
                modal=True,
                title=ui.text("Delete this session?", size=ui.SIZE_H3, weight=ft.FontWeight.W_600),
                content=ui.text("The critique and scores will be removed from your journal."),
                actions=[
                    ft.TextButton("Cancel", on_click=lambda _: page.pop_dialog()),
                    ft.TextButton("Delete", on_click=do_delete, style=ft.ButtonStyle(color=ui.ERROR)),
                ],
            )
        )

    body = [
        *results_view.build_results(entry),
        ft.Row(
            [
                ui.outline_button("Back to journal", lambda e: state.go(page, "/journal"), icon=ft.Icons.ARROW_BACK),
                ui.outline_button("Delete session", confirm_delete, icon=ft.Icons.DELETE_OUTLINE, color=ui.ERROR),
            ],
            wrap=True,
            spacing=16,
        ),
    ]
    return ui.scaffold("/journal/entry", body, title="Journal entry")
