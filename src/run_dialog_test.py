import flet as ft


def main(page: ft.Page):
    dlg = ft.AlertDialog(
        title=ft.Text("Test Dialog"),
        content=ft.Text("If you see this, dialogs work!"),
        actions=[],
        alignment=ft.alignment.center,
        on_dismiss=lambda e: print("Dialog dismissed!"),
        title_padding=ft.padding.all(25),
    )

    ok_button = ft.TextButton(
        "OK",
        # FIX: use page.close() — page.dialog / setattr pattern is deprecated
        # in Flet 0.24+
        on_click=lambda e: page.close(dlg),
    )
    dlg.actions = [ok_button]

    # FIX: use page.open() instead of setting page.dialog and toggling .open
    page.add(
        ft.ElevatedButton("Show Dialog", on_click=lambda e: page.open(dlg))
    )


# FIX: ft.app() was at module level — would run on import, not only when
# executed directly.
if __name__ == "__main__":
    ft.app(target=main)
