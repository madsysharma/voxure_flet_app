import flet as ft

# Color palette from the portfolio
NAVY = "#1e3a5f"
LAVENDER = "#b19cd9"
PEACH = "#ffb6a3"
LIGHT_LAVENDER = "#e6defc"
DARK_NAVY = "#0f1f35"
TEXT_PRIMARY = "#2c3e50"
TEXT_LIGHT = "#6c757d"
WHITE = "#ffffff"
GRAY_BG = "#f8f9fa"

def get_theme():
    return ft.Theme(
        font_family="Aptos",
        color_scheme=ft.ColorScheme(
            primary=NAVY,
            secondary=LAVENDER,
        ),
    )

def create_app_header():
    return ft.Column(
        controls=[
            ft.Text(
                "VOXURE",
                theme_style=ft.TextThemeStyle.DISPLAY_SMALL,
                weight=ft.FontWeight.BOLD,
                color=NAVY,
                spans=[
                    ft.TextSpan(
                        "™",
                        ft.TextStyle(
                            size=12,
                            color=NAVY,
                            weight=ft.FontWeight.NORMAL,
                        ),
                    )
                ],
            ),
            ft.Text(
                "Your Personal AI Vocal Coach",
                theme_style=ft.TextThemeStyle.TITLE_LARGE,
                color=TEXT_LIGHT,
                weight=ft.FontWeight.W_300,
                text_align=ft.TextAlign.CENTER,
            ),
        ],
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=5,
    )

def create_placeholder_container(title_text, content_widget=None):
    return ft.Container(
        content=ft.Column(
            [
                ft.Text(
                    title_text,
                    theme_style=ft.TextThemeStyle.TITLE_MEDIUM,
                    color=NAVY,
                ),
                ft.Divider(color=LAVENDER),
                content_widget
                if content_widget
                else ft.Container(height=5),
            ]
        ),
        padding=15,
        bgcolor=ft.colors.with_opacity(0.05, LAVENDER),
        border_radius=8,
        margin=ft.margin.only(top=10),
        shadow=ft.BoxShadow(
            blur_radius=5, color=ft.colors.with_opacity(0.1, DARK_NAVY)
        ),
    )

def on_hover_animation(e):
    e.control.scale = ft.Scale(1.05 if e.data == "true" else 1)
    e.control.shadow = ft.BoxShadow(
        spread_radius=2,
        blur_radius=10,
        color=ft.colors.with_opacity(0.3, LAVENDER)
        if e.data == "true"
        else None,
        offset=ft.Offset(0, 0),
        blur_style=ft.ShadowBlurStyle.NORMAL,
    )
    e.control.update()
