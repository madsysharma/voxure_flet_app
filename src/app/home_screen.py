"""
home_screen.py — the user's home page.

From here the flow branches to "Get Vocal Coaching & Critique" (live or
pre-recorded) and to the progress journal, as in the app-flow diagram.  The
previous app had no home page: the camera screen doubled as one.
"""

from __future__ import annotations

from typing import Any, Dict, List

import flet as ft

from . import data_manager, results_view, state, ui


def _action_card(icon: ft.IconData, title: str, blurb: str, on_click, cta: str) -> ft.Container:
    return ui.card(
        ft.Column(
            [
                ft.Icon(icon, size=36, color=ui.LAVENDER),
                ui.text(title, size=ui.SIZE_H2, weight=ft.FontWeight.W_600, color=ui.NAVY),
                ui.text(blurb, color=ui.TEXT_LIGHT),
                ft.Row(
                    [ui.text(cta, weight=ft.FontWeight.W_500, color=ui.NAVY), ft.Icon(ft.Icons.ARROW_FORWARD, color=ui.NAVY, size=18)],
                    spacing=6,
                ),
            ],
            spacing=12,
        ),
        on_click=on_click,
        col={"xs": 12, "md": 6},
    )


def _profile_summary(user: Dict[str, Any]) -> ft.Column:
    rows: List[ft.Control] = []
    meta = [x for x in (user.get("singer_type"), user.get("role"), f"Age {user['age']}" if user.get("age") else "") if x]
    if meta:
        rows.append(ft.Row([ui.tag(m) for m in meta], wrap=True, spacing=8, run_spacing=8))
    if user.get("genres_practiced"):
        rows.append(
            ft.Row(
                [ui.label("Sings"), *[ui.tag(g) for g in user["genres_practiced"]]],
                wrap=True, spacing=8, run_spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
    if user.get("genres_learn"):
        rows.append(
            ft.Row(
                [ui.label("Learning"), *[ui.tag(g, selected=True) for g in user["genres_learn"]]],
                wrap=True, spacing=8, run_spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
    if user.get("goals"):
        rows.append(ui.text(f"Goal: {user['goals']}", color=ui.TEXT_LIGHT, italic=True))
    return ft.Column(rows, spacing=10)


def create_home_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    entries = data_manager.journal_for(user)

    def open_journal(_):
        if user.get("journal_enabled", True):
            state.go(page, "/journal")
            return
        data_manager.update_user(user["id"], {"journal_enabled": True})
        ui.show_message(page, "Progress journal turned on.")
        state.go(page, "/journal")

    journal_blurb = (
        f"{len(entries)} session{'s' if len(entries) != 1 else ''} recorded. "
        "Track your scores and posture over time."
        if user.get("journal_enabled", True)
        else "Your journal is off, so sessions aren't being saved."
    )
    body: List[ft.Control] = [
        ui.section_header(
            f"Welcome back, {user['name']}" if entries else f"Welcome, {user['name']}",
            "What would you like to work on today?",
        ),
        _profile_summary(user),
        ft.ResponsiveRow(
            [
                _action_card(
                    ft.Icons.RECORD_VOICE_OVER,
                    "Get vocal coaching & critique",
                    "Record yourself live or upload a performance. Voxure analyses your "
                    "posture frame by frame alongside your breath control, agility, "
                    "phonation, resonance and stamina.",
                    lambda e: state.go(page, "/coaching"),
                    "Start a session",
                ),
                _action_card(
                    ft.Icons.AUTO_GRAPH,
                    "Progress journal",
                    journal_blurb,
                    open_journal,
                    "Open journal" if user.get("journal_enabled", True) else "Turn on journal",
                ),
            ],
            spacing=20,
            run_spacing=20,
        ),
    ]

    if entries:
        latest = entries[0]
        body += [
            ui.subheading("Your latest session"),
            ui.card(
                results_view.entry_summary(latest),
                on_click=lambda e: (state.set_selected_entry(page, latest["id"]), state.go(page, "/journal/entry")),
                padding=24,
            ),
        ]

    actions = [
        ft.IconButton(ft.Icons.EDIT, icon_color=ui.NAVY, tooltip="Edit profile", on_click=lambda e: state.go(page, "/edit_profile")),
        ft.IconButton(
            ft.Icons.SWAP_HORIZ,
            icon_color=ui.NAVY,
            tooltip="Switch profile",
            on_click=lambda e: (state.set_current_user(page, None), state.go(page, "/users")),
        ),
    ]
    return ui.scaffold("/home", body, title="Home", actions=actions)
