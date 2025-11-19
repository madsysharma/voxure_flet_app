import flet as ft
from . import ui
from . import data_manager

def create_journal_screen(page: ft.Page):
    user = page.session.get("selected_user")
    if not user:
        page.go("/users")
        return ft.View()

    journal = data_manager.load_journal()
    user_entries = [entry for entry in journal if entry["user"] == user["name"]]

    def select_entry(entry):
        page.session.set("selected_journal_entry", entry)
        page.go("/journal_entry")

    entry_controls = [
        ft.ListTile(
            title=ft.Text(f"Session on {entry['date']}"),
            subtitle=ft.Text(entry["summary"].split('.')[0] + "..."),
            on_click=lambda e, ent=entry: select_entry(ent)
        )
        for entry in user_entries
    ]

    return ft.View(
        "/journal",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text("Your Vocal Journal", size=30, weight=ft.FontWeight.BOLD, color=ui.NAVY),
                    ft.Column(entry_controls, scroll=ft.ScrollMode.AUTO, expand=True)
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            )
        ],
        bgcolor=ui.GRAY_BG,
    )

def create_journal_entry_screen(page: ft.Page):
    entry = page.session.get("selected_journal_entry")
    if not entry:
        page.go("/journal")
        return ft.View()

    critique_bubbles = [
        ft.Container(
            content=ft.Row([
                ft.Text(cb["timestamp"], size=12, color=ui.TEXT_LIGHT),
                ft.Container(
                    content=ft.Text(cb["critique"], size=14, color=ui.WHITE),
                    bgcolor=ui.NAVY,
                    border_radius=8,
                    padding=10,
                    margin=ft.margin.only(left=10)
                )
            ]),
            margin=ft.margin.only(bottom=8)
        )
        for i, cb in enumerate(entry["critique"])
    ]

    return ft.View(
        "/journal_entry",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text(f"Journal Entry: {entry['date']}", size=24, color=ui.NAVY),
                    ft.Text("Summary:", size=18, color=ui.NAVY),
                    ft.Text(entry["summary"], size=16),
                    ft.Text("Critique:", size=18, color=ui.NAVY),
                    ft.Column(critique_bubbles, scroll=ft.ScrollMode.AUTO, height=200),
                    ft.ElevatedButton("Back to Journal", on_click=lambda e: page.go("/journal"), bgcolor=ui.NAVY, color=ui.WHITE)
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            )
        ],
        bgcolor=ui.GRAY_BG,
    )
