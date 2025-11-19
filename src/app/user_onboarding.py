import flet as ft
from . import ui
from . import data_manager

def create_user_selection_screen(page: ft.Page):
    users = data_manager.load_users()

    def select_user(user):
        page.session.set("selected_user", user)
        page.go("/main")

    def create_user_card(user):
        return ft.Container(
            content=ft.Column(
                [
                    ft.Icon(ft.icons.PERSON, size=48, color=ui.NAVY),
                    ft.Text(user["name"], size=18, weight=ft.FontWeight.BOLD, color=ui.TEXT_PRIMARY),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=10,
            ),
            padding=20,
            border_radius=10,
            bgcolor=ui.WHITE,
            on_click=lambda e, u=user: select_user(u),
            shadow=ft.BoxShadow(
                spread_radius=1,
                blur_radius=10,
                color=ft.colors.with_opacity(0.1, ui.DARK_NAVY),
            ),
        )

    user_cards = [create_user_card(user) for user in users]

    add_user_card = ft.Container(
        content=ft.Column(
            [
                ft.Icon(ft.icons.ADD, size=48, color=ui.NAVY),
                ft.Text("Add User", size=18, weight=ft.FontWeight.BOLD, color=ui.TEXT_PRIMARY),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=10,
        ),
        padding=20,
        border_radius=10,
        bgcolor=ui.WHITE,
        on_click=lambda e: page.go("/create_user"),
        shadow=ft.BoxShadow(
            spread_radius=1,
            blur_radius=10,
            color=ft.colors.with_opacity(0.1, ui.DARK_NAVY),
        ),
    )

    user_cards.append(add_user_card)

    return ft.View(
        "/users",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    ft.GridView(
                        runs_count=5,
                        max_extent=150,
                        child_aspect_ratio=1.0,
                        spacing=10,
                        run_spacing=10,
                        controls=user_cards,
                    ),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20,
            )
        ],
        bgcolor=ui.GRAY_BG,
    )

def create_user_creation_screen(page: ft.Page):
    name_field = ft.TextField(label="Name", border_color=ui.NAVY)

    def save_user(e):
        users = data_manager.load_users()
        users.append({"name": name_field.value})
        data_manager.save_users(users)
        page.go("/users")

    return ft.View(
        "/create_user",
        controls=[
            ft.Column(
                [
                    ui.create_app_header(),
                    name_field,
                    ft.ElevatedButton("Create User", on_click=save_user, bgcolor=ui.NAVY, color=ui.WHITE),
                ],
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=20,
            )
        ],
        bgcolor=ui.GRAY_BG,
    )
