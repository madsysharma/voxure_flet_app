"""
coaching_screen.py — "Get Vocal Coaching & Critique".

The user chooses between a live recording and a pre-recorded performance,
as in the app-flow diagram, and can opt in to the slower generative extras
(Dia narration, DiffSinger sung demo).
"""

from __future__ import annotations

from typing import Any, Dict

import flet as ft

from . import data_manager, state, ui


def _choice(icon: ft.IconData, title: str, blurb: str, route: str, page: ft.Page) -> ft.Container:
    return ui.card(
        ft.Column(
            [
                ft.Icon(icon, size=40, color=ui.LAVENDER),
                ui.text(title, size=ui.SIZE_H2, weight=ft.FontWeight.W_600, color=ui.NAVY),
                ui.text(blurb, color=ui.TEXT_LIGHT),
                ft.Row([ui.text("Continue", weight=ft.FontWeight.W_500, color=ui.NAVY),
                        ft.Icon(ft.Icons.ARROW_FORWARD, size=18, color=ui.NAVY)], spacing=6),
            ],
            spacing=12,
        ),
        on_click=lambda e: state.go(page, route),
        col={"xs": 12, "md": 6},
    )


def create_coaching_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    settings: Dict[str, Any] = dict(user.get("settings") or {})

    def toggle(key: str):
        def handler(e: ft.Event) -> None:
            settings[key] = bool(e.control.value)
            data_manager.update_user(user["id"], {"settings": settings})
        return handler

    options = ui.card(
        ft.Column(
            [
                ui.label("Extras (slower, optional)"),
                ft.Switch(
                    label="Spoken feedback — read the critique aloud with Nari Dia 1.6B",
                    value=bool(settings.get("narration")),
                    on_change=toggle("narration"),
                    active_color=ui.NAVY,
                    label_text_style=ui.text_style(ui.SIZE_SMALL + 1),
                ),
                ft.Switch(
                    label="Sung demo — synthesise your lyrics with DiffSinger (needs a local DiffSinger checkout)",
                    value=bool(settings.get("sung_demo")),
                    on_change=toggle("sung_demo"),
                    active_color=ui.NAVY,
                    label_text_style=ui.text_style(ui.SIZE_SMALL + 1),
                ),
            ],
            spacing=10,
        ),
        padding=24,
        bgcolor=ui.GRAY_BG,
    )

    tips = ft.Column(
        [
            ui.subheading("For the most accurate feedback"),
            *[
                ft.Row([ft.Icon(ft.Icons.CHECK, size=18, color=ui.LAVENDER), ui.text(t, size=ui.SIZE_SMALL + 1, expand=True)],
                       vertical_alignment=ft.CrossAxisAlignment.START)
                for t in (
                    "Stand 2–3 m from the camera so your head, hips and knees are in frame.",
                    "Face the camera for shoulder and head checks; turn side-on to check head, back and pelvis alignment.",
                    "Use a quiet room and keep the microphone at a constant distance.",
                    "Sing at least 30 seconds so stamina and consistency can be judged.",
                )
            ],
        ],
        spacing=10,
    )

    body = [
        ui.section_header("Vocal coaching & critique", "How would you like to be coached today?"),
        ft.ResponsiveRow(
            [
                _choice(ft.Icons.VIDEOCAM, "Live recording",
                        "Sing in front of your camera with real-time posture cues, then get a full critique "
                        "of the take.", "/coaching/live", page),
                _choice(ft.Icons.VIDEO_LIBRARY, "Pre-recorded performance",
                        "Upload a video of a rehearsal or a show and get a frame-by-frame posture and "
                        "vocal analysis.", "/coaching/upload", page),
            ],
            spacing=20,
            run_spacing=20,
        ),
        options,
        tips,
    ]
    return ui.scaffold("/coaching", body, title="Coaching")
