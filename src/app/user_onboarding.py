import flet as ft
from . import ui
from . import data_manager


def create_user_selection_screen(page: ft.Page) -> ft.View:
    users = data_manager.load_users()

    def select_user(user):
        page.session.set("selected_user", user)
        page.go("/main")

    def create_user_card(user) -> ft.Container:
        return ft.Container(
            content=ft.Column(
                [
                    ft.Icon(ft.icons.PERSON, size=48, color=ui.NAVY),
                    ft.Text(
                        user["name"],
                        size=ui.SIZE_BODY,
                        weight=ft.FontWeight.BOLD,
                        font_family=ui.FONT_SUBHEAD,
                        color=ui.TEXT_PRIMARY,
                        text_align=ft.TextAlign.CENTER,
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=10,
            ),
            padding=20,
            border_radius=ui.BORDER_RADIUS,
            bgcolor=ui.WHITE,
            on_click=lambda e, u=user: select_user(u),
            shadow=ui.CARD_SHADOW,
        )

    user_cards = [create_user_card(u) for u in users]

    add_user_card = ft.Container(
        content=ft.Column(
            [
                ft.Icon(ft.icons.ADD, size=48, color=ui.NAVY),
                ft.Text(
                    "Add User",
                    size=ui.SIZE_BODY,
                    weight=ft.FontWeight.BOLD,
                    font_family=ui.FONT_SUBHEAD,
                    color=ui.TEXT_PRIMARY,
                    text_align=ft.TextAlign.CENTER,
                ),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=10,
        ),
        padding=20,
        border_radius=ui.BORDER_RADIUS,
        bgcolor=ui.WHITE,
        on_click=lambda e: page.go("/create_user"),
        shadow=ui.CARD_SHADOW,
    )
    user_cards.append(add_user_card)

    return ft.View(
        "/users",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text(
                        "Select a Profile",
                        size=ui.SIZE_H2,
                        font_family=ui.FONT_HEADING,
                        color=ui.NAVY,
                        text_align=ft.TextAlign.CENTER,
                    ),
                    ft.GridView(
                        runs_count=5,
                        max_extent=150,
                        child_aspect_ratio=1.0,
                        spacing=10,
                        run_spacing=10,
                        controls=user_cards,
                        expand=True,           # FIX: allow grid to fill space
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20,
                expand=True,                   # FIX: column must expand
            )
        ],
        bgcolor=ui.GRAY_BG,
        scroll=ft.ScrollMode.AUTO,            # FIX: allow scroll if many users
        padding=20,
    )


def create_user_creation_screen(page: ft.Page) -> ft.View:
    error_text = ft.Text(
        "",
        color=ui.PEACH,
        size=ui.SIZE_CAPTION,
        font_family=ui.FONT_ITALIC,
        visible=False,
    )
    name_field = ft.TextField(
        label="Name",
        border_color=ui.NAVY,
        focused_border_color=ui.LAVENDER,
        text_style=ft.TextStyle(font_family=ui.FONT_BODY, size=ui.SIZE_BODY),
        label_style=ft.TextStyle(font_family=ui.FONT_BODY, color=ui.TEXT_LIGHT),
    )

    def save_user(e):
        # FIX: validate that name is not blank before saving
        name = (name_field.value or "").strip()
        if not name:
            error_text.value = "Name cannot be empty."
            error_text.visible = True
            error_text.update()
            return
        users = data_manager.load_users()
        # FIX: return a copy from load_users so we're not mutating the cache
        users = list(users)
        users.append({"name": name})
        data_manager.save_users(users)
        page.go("/users")

    return ft.View(
        "/create_user",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.Text(
                        "Create New Profile",
                        size=ui.SIZE_H2,
                        font_family=ui.FONT_HEADING,
                        color=ui.NAVY,
                    ),
                    name_field,
                    error_text,
                    ft.ElevatedButton(
                        "Create User",
                        on_click=save_user,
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
                spacing=20,
            )
        ],
        bgcolor=ui.GRAY_BG,
        padding=20,
    )
