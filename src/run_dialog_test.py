"""Manual smoke test for dialogs (Flet 1.x): run `python run_dialog_test.py`."""

import flet as ft


def main(page: ft.Page):
    dlg = ft.AlertDialog(
        title=ft.Text("Test Dialog"),
        content=ft.Text("If you see this, dialogs work!"),
        alignment=ft.Alignment.CENTER,
        on_dismiss=lambda e: print("Dialog dismissed!"),
        title_padding=ft.Padding.all(25),
        # Flet 1.x: page.open()/page.close() were replaced by
        # page.show_dialog()/page.pop_dialog().
        actions=[ft.TextButton("OK", on_click=lambda e: page.pop_dialog())],
    )
    page.add(ft.Button("Show Dialog", on_click=lambda e: page.show_dialog(dlg)))


if __name__ == "__main__":
    ft.run(main)
