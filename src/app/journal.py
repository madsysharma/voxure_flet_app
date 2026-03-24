import flet as ft
from . import ui
from . import data_manager


def create_journal_screen(page: ft.Page) -> ft.View:
    user = page.session.get("selected_user")
    if not user:
        # FIX: schedule redirect instead of calling page.go() directly inside
        # route_change (which would be re-entrant and could cause a loop).
        import threading
        threading.Timer(0, lambda: page.go("/users")).start()
        return ft.View(
            "/journal",
            controls=[ft.Text("Redirecting…", color=ui.TEXT_LIGHT)],
            bgcolor=ui.GRAY_BG,
        )

    journal = data_manager.load_journal()
    user_entries = [e for e in journal if e.get("user") == user["name"]]

    def select_entry(entry):
        page.session.set("selected_journal_entry", entry)
        page.go("/journal_entry")

    if user_entries:
        entry_controls = [
            ft.Container(
                content=ft.ListTile(
                    title=ft.Text(
                        f"Session on {entry.get('date', 'Unknown date')}",
                        font_family=ui.FONT_SUBHEAD,
                        size=ui.SIZE_BODY,
                        color=ui.TEXT_PRIMARY,
                    ),
                    subtitle=ft.Text(
                        # FIX: 'summary' key may not exist — fall back to
                        # the first 80 chars of 'critique' (or a placeholder)
                        _entry_preview(entry),
                        font_family=ui.FONT_BODY,
                        size=ui.SIZE_CAPTION,
                        color=ui.TEXT_LIGHT,
                    ),
                    on_click=lambda e, ent=entry: select_entry(ent),
                ),
                bgcolor=ui.WHITE,
                border_radius=ui.BORDER_RADIUS,
                shadow=ui.CARD_SHADOW,
                margin=ft.margin.only(bottom=8),
            )
            for entry in user_entries
        ]
    else:
        entry_controls = [
            ft.Text(
                "No journal entries yet.  Complete a coaching session to get started!",
                color=ui.TEXT_LIGHT,
                font_family=ui.FONT_ITALIC,
                size=ui.SIZE_BODY,
                text_align=ft.TextAlign.CENTER,
            )
        ]

    return ft.View(
        "/journal",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text(
                        "Your Vocal Journal",
                        size=ui.SIZE_H1,
                        weight=ft.FontWeight.BOLD,
                        font_family=ui.FONT_HEADING,
                        color=ui.NAVY,
                    ),
                    ft.Column(
                        entry_controls,
                        scroll=ft.ScrollMode.AUTO,
                        expand=True,
                        spacing=4,
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20,
                expand=True,
            )
        ],
        bgcolor=ui.GRAY_BG,
        scroll=ft.ScrollMode.AUTO,
        padding=20,
    )


def _entry_preview(entry: dict) -> str:
    """Return a short readable preview of a journal entry."""
    # FIX: handle both string critique (from RAG pipeline) and legacy
    # list-of-dicts format for backward compatibility.
    critique = entry.get("critique", "")
    if isinstance(critique, list) and critique:
        critique = critique[0].get("critique", "")
    summary = entry.get("summary") or str(critique)
    first_sentence = summary.split(".")[0] if "." in summary else summary
    return (first_sentence[:80] + "…") if len(first_sentence) > 80 else first_sentence + "…"


def create_journal_entry_screen(page: ft.Page) -> ft.View:
    entry = page.session.get("selected_journal_entry")
    if not entry:
        # FIX: safe redirect
        import threading
        threading.Timer(0, lambda: page.go("/journal")).start()
        return ft.View(
            "/journal_entry",
            controls=[ft.Text("Redirecting…", color=ui.TEXT_LIGHT)],
            bgcolor=ui.GRAY_BG,
        )

    # FIX: handle both list[dict] and plain string for entry["critique"]
    raw_critique = entry.get("critique", "")
    if isinstance(raw_critique, list):
        critique_bubbles = [
            ft.Container(
                content=ft.Row(
                    [
                        ft.Text(
                            cb.get("timestamp", ""),
                            size=ui.SIZE_SMALL,
                            color=ui.TEXT_LIGHT,
                            font_family=ui.FONT_BODY,
                        ),
                        ft.Container(
                            content=ft.Text(
                                cb.get("critique", ""),
                                size=ui.SIZE_CAPTION,
                                color=ui.WHITE,
                                font_family=ui.FONT_BODY,
                            ),
                            bgcolor=ui.NAVY,
                            border_radius=8,
                            padding=10,
                            margin=ft.margin.only(left=10),
                        ),
                    ]
                ),
                margin=ft.margin.only(bottom=8),
            )
            for cb in raw_critique
        ]
    else:
        # Plain string critique — display as a single bubble
        critique_bubbles = [
            ft.Container(
                content=ft.Text(
                    str(raw_critique),
                    size=ui.SIZE_CAPTION,
                    color=ui.WHITE,
                    font_family=ui.FONT_BODY,
                ),
                bgcolor=ui.NAVY,
                border_radius=8,
                padding=15,
            )
        ]

    # FIX: "summary" is optional — fall back gracefully
    summary_text = entry.get("summary") or entry.get("performance_description") or "No summary available."

    return ft.View(
        "/journal_entry",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text(
                        f"Journal Entry: {entry.get('date', 'Unknown date')}",
                        size=ui.SIZE_H2,
                        font_family=ui.FONT_HEADING,
                        color=ui.NAVY,
                    ),
                    ft.Text(
                        "Summary",
                        size=ui.SIZE_H3,
                        font_family=ui.FONT_SUBHEAD,
                        color=ui.NAVY,
                    ),
                    ft.Text(
                        summary_text,
                        size=ui.SIZE_BODY,
                        font_family=ui.FONT_BODY,
                    ),
                    ft.Text(
                        "Critique",
                        size=ui.SIZE_H3,
                        font_family=ui.FONT_SUBHEAD,
                        color=ui.NAVY,
                    ),
                    ft.Column(
                        critique_bubbles,
                        scroll=ft.ScrollMode.AUTO,
                        height=200,
                    ),
                    ft.ElevatedButton(
                        "Back to Journal",
                        on_click=lambda e: page.go("/journal"),
                        style=ft.ButtonStyle(
                            bgcolor=ui.NAVY,
                            color=ui.WHITE,
                            shape=ft.RoundedRectangleBorder(
                                radius=ui.BORDER_RADIUS
                            ),
                            text_style=ft.TextStyle(
                                font_family=ui.FONT_SUBHEAD,
                                size=ui.SIZE_BODY,
                            ),
                        ),
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=15,
            )
        ],
        bgcolor=ui.GRAY_BG,
        scroll=ft.ScrollMode.AUTO,
        padding=20,
    )
