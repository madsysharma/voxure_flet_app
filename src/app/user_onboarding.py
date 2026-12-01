"""
user_onboarding.py — profile picker and the create / edit profile form.

The "Create New User" step of the app flow asks for:
  a) name  b) age  c) singer type  d) genres learned / practised
  e) new genres to learn  f) voice-improvement goals  g) progress so far
  h) whether to keep a progress journal
The previous form only collected a name, so every profile was missing the
context the critique is supposed to be personalised with.  Singer *role*
(lead, backing, choir…) is collected too, since the deck targets
role-specific coaching.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import flet as ft

from . import data_manager, state, ui

VOICE_TYPES = [
    "Soprano", "Mezzo-soprano", "Contralto / Alto", "Countertenor",
    "Tenor", "Baritone", "Bass", "Not sure yet",
]
ROLES = [
    "Lead vocalist", "Backing vocalist", "Choir / chorus member",
    "Solo / classical performer", "Music student", "Vocal coach",
]
GENRES = [
    "Pop", "Rock", "Jazz", "Broadway", "R&B", "Soul", "Gospel", "Classical",
    "Opera", "Country", "Folk", "Blues", "Hip-hop", "Metal", "K-pop",
    "Indian classical", "Bollywood", "A cappella",
]


# ---------------------------------------------------------------------------
# Profile picker (landing page)
# ---------------------------------------------------------------------------
def _avatar(name: str, size: int = 64) -> ft.Container:
    initial = (name.strip()[:1] or "?").upper()
    return ft.Container(
        content=ui.text(initial, size=size * 0.42, weight=ft.FontWeight.BOLD, color=ui.WHITE),
        width=size,
        height=size,
        border_radius=size / 2,
        alignment=ft.Alignment.CENTER,
        gradient=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=[ui.NAVY, ui.LAVENDER],
        ),
    )


def create_user_selection_screen(page: ft.Page) -> ft.View:
    users = data_manager.load_users()

    def select_user(user: Dict[str, Any]) -> None:
        state.set_current_user(page, user)
        state.go(page, "/home")

    def confirm_delete(user: Dict[str, Any]) -> None:
        def do_delete(_):
            page.pop_dialog()
            data_manager.delete_user(user["id"])
            current = state.current_user(page)
            if current is None or current["id"] == user["id"]:
                state.set_current_user(page, None)
            ui.show_message(page, f"Deleted profile “{user['name']}”.")
            state.go(page, "/users?refresh=" + user["id"])

        page.show_dialog(
            ft.AlertDialog(
                modal=True,
                title=ui.text("Delete profile?", size=ui.SIZE_H3, weight=ft.FontWeight.W_600),
                content=ui.text(
                    f"This removes “{user['name']}” and all of their journal entries. "
                    "This cannot be undone."
                ),
                actions=[
                    ft.TextButton("Cancel", on_click=lambda _: page.pop_dialog()),
                    ft.TextButton(
                        "Delete",
                        on_click=do_delete,
                        style=ft.ButtonStyle(color=ui.ERROR),
                    ),
                ],
            )
        )

    def user_card(user: Dict[str, Any]) -> ft.Container:
        n_sessions = len(data_manager.journal_for(user))
        details = " · ".join(
            x for x in (user.get("singer_type"), user.get("role")) if x
        ) or "Profile"
        return ui.card(
            ft.Column(
                [
                    ft.Row(
                        [
                            _avatar(user["name"]),
                            ft.IconButton(
                                ft.Icons.DELETE_OUTLINE,
                                icon_color=ui.TEXT_LIGHT,
                                tooltip="Delete profile",
                                on_click=lambda e, u=user: confirm_delete(u),
                            ),
                        ],
                        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                        vertical_alignment=ft.CrossAxisAlignment.START,
                    ),
                    ui.text(user["name"], size=ui.SIZE_H2, weight=ft.FontWeight.W_600, color=ui.NAVY),
                    ui.text(details, size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT),
                    ui.label(f"{n_sessions} session{'s' if n_sessions != 1 else ''} in journal"),
                ],
                spacing=8,
            ),
            on_click=lambda e, u=user: select_user(u),
            padding=24,
            col={"xs": 12, "sm": 6, "md": 4},
        )

    add_card = ui.card(
        ft.Column(
            [
                ft.Container(
                    ft.Icon(ft.Icons.PERSON_ADD, size=30, color=ui.NAVY),
                    width=64,
                    height=64,
                    border_radius=32,
                    border=ft.Border.all(2, ui.NAVY),
                    alignment=ft.Alignment.CENTER,
                ),
                ui.text("Create new profile", size=ui.SIZE_H2, weight=ft.FontWeight.W_600, color=ui.NAVY),
                ui.text("New here? Tell Voxure about your voice.", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT),
            ],
            spacing=8,
        ),
        on_click=lambda e: state.go(page, "/create_user"),
        padding=24,
        col={"xs": 12, "sm": 6, "md": 4},
    )

    hero = ft.Column(
        [
            ui.gradient_text(
                "Voxure", size=ui.SIZE_HERO, colors=(ui.NAVY, ui.LAVENDER, ui.PEACH), letter_spacing=-2
            ),
            ui.text(
                "Your personal AI vocal coach",
                size=ui.SIZE_SUBTITLE,
                weight=ft.FontWeight.W_300,
                color=ui.TEXT_LIGHT,
                letter_spacing=2,
            ),
        ],
        spacing=4,
    )

    body: List[ft.Control] = [
        hero,
        ui.subheading("Who's singing today?" if users else "Let's get you set up"),
        ft.ResponsiveRow([*(user_card(u) for u in users), add_card], spacing=20, run_spacing=20),
    ]
    return ui.scaffold("/users", body, title="Profiles")


# ---------------------------------------------------------------------------
# Create / edit form
# ---------------------------------------------------------------------------
def _choice_tags(options: List[str], selected: List[str]) -> tuple[ft.Row, Callable[[], List[str]]]:
    """Multi-select tag group styled like the portfolio's .skill-tag."""
    chosen = {o for o in selected}
    extra = [s for s in selected if s not in options]  # keep custom genres
    row = ft.Row(wrap=True, spacing=8, run_spacing=8)

    def build() -> None:
        row.controls = [tag_for(o) for o in [*options, *extra]]

    def tag_for(option: str) -> ft.Container:
        def toggle(_):
            chosen.symmetric_difference_update({option})
            build()
            ui.safe_update(row)

        t = ui.tag(option, selected=option in chosen)
        t.on_click = toggle
        t.ink = True
        return t

    build()
    return row, lambda: [o for o in [*options, *extra] if o in chosen]


def _profile_form(
    page: ft.Page,
    route: str,
    heading: str,
    subheading: str,
    initial: Optional[Dict[str, Any]],
    submit_label: str,
    on_saved: Callable[[Dict[str, Any]], None],
) -> ft.View:
    p = {**data_manager.PROFILE_DEFAULTS, **(initial or {})}
    editing_id = p.get("id")

    name = ui.text_field("Name *", value=p["name"], autofocus=True, max_length=40)
    age = ui.text_field(
        "Age",
        value=str(p["age"] or ""),
        input_filter=ft.NumbersOnlyInputFilter(),
        max_length=3,
        width=160,
    )
    voice = ui.dropdown(
        "Singer type (voice)",
        [(v, v) for v in VOICE_TYPES],
        value=p["singer_type"] if p["singer_type"] in VOICE_TYPES else None,
        width=260,
    )
    role = ui.dropdown(
        "Role",
        [(r, r) for r in ROLES],
        value=p["role"] if p["role"] in ROLES else None,
        width=300,
    )
    practiced_row, get_practiced = _choice_tags(GENRES, list(p["genres_practiced"]))
    learn_row, get_learn = _choice_tags(GENRES, list(p["genres_learn"]))
    goals = ui.text_field(
        "Voice improvement goals",
        value=p["goals"],
        multiline=True,
        min_lines=2,
        max_lines=4,
        hint_text="e.g. better breath support on long phrases, stronger belt above C5",
    )
    progress = ui.text_field(
        "Progress so far",
        value=p["progress"],
        multiline=True,
        min_lines=2,
        max_lines=4,
        hint_text="e.g. 2 years of lessons, Grade 5 ABRSM, sing in a weekly choir",
    )
    journal_switch = ft.Switch(
        label="Keep a progress journal of my coaching sessions",
        value=bool(p["journal_enabled"]),
        active_color=ui.NAVY,
        label_text_style=ui.text_style(ui.SIZE_BODY),
    )
    error = ui.text("", color=ui.ERROR, size=ui.SIZE_SMALL, visible=False)

    def submit(_=None) -> None:
        value = (name.value or "").strip()
        problems = []
        if not value:
            problems.append("Please enter a name.")
        elif data_manager.name_taken(value, exclude_id=editing_id):
            problems.append(f"A profile called “{value}” already exists.")
        if age.value:
            try:
                if not 5 <= int(age.value) <= 110:
                    problems.append("Age should be between 5 and 110.")
            except ValueError:
                problems.append("Age must be a number.")
        if problems:
            error.value = " ".join(problems)
            error.visible = True
            ui.safe_update(error)
            return

        profile = {
            "name": value,
            "age": age.value or "",
            "singer_type": voice.value or "",
            "role": role.value or "",
            "genres_practiced": get_practiced(),
            "genres_learn": get_learn(),
            "goals": (goals.value or "").strip(),
            "progress": (progress.value or "").strip(),
            "journal_enabled": bool(journal_switch.value),
        }
        if editing_id:
            saved = data_manager.update_user(editing_id, profile)
        else:
            saved = data_manager.create_user(profile)
        if saved:
            on_saved(saved)

    name.on_submit = submit

    body: List[ft.Control] = [
        ui.section_header(heading, subheading),
        ft.Row([ft.Container(name, expand=True), age], spacing=16),
        ft.Row([voice, role], spacing=16, wrap=True),
        ui.subheading("Genres you've learned or practised"),
        practiced_row,
        ui.subheading("New genres you'd like to learn"),
        learn_row,
        ui.subheading("Goals & progress"),
        goals,
        progress,
        journal_switch,
        error,
        ft.Row(
            [
                ui.primary_button(submit_label, submit, icon=ft.Icons.CHECK),
                ui.outline_button("Cancel", lambda e: state.go(page, "/home" if editing_id else "/users")),
            ],
            spacing=16,
        ),
    ]
    return ui.scaffold(route, body, title=heading)


def create_user_creation_screen(page: ft.Page) -> ft.View:
    def saved(user: Dict[str, Any]) -> None:
        state.set_current_user(page, user)
        ui.show_message(page, f"Welcome to Voxure, {user['name']}!")
        state.go(page, "/home")

    return _profile_form(
        page,
        "/create_user",
        "Create your profile",
        "Voxure tailors posture and vocal feedback to your voice, genres and goals.",
        None,
        "Create profile",
        saved,
    )


def create_profile_edit_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)

    def saved(updated: Dict[str, Any]) -> None:
        ui.show_message(page, "Profile updated.")
        state.go(page, "/home")

    return _profile_form(
        page,
        "/edit_profile",
        "Edit profile",
        "Keep your goals and genres up to date so the coaching stays relevant.",
        user,
        "Save changes",
        saved,
    )
