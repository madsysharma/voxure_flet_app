import flet as ft

# ---------------------------------------------------------------------------
# Design tokens — portfolio colour palette
# ---------------------------------------------------------------------------
NAVY          = "#1e3a5f"
LAVENDER      = "#b19cd9"
PEACH         = "#ffb6a3"
LIGHT_LAVENDER = "#e6defc"
DARK_NAVY     = "#0f1f35"
TEXT_PRIMARY  = "#2c3e50"
TEXT_LIGHT    = "#6c757d"
WHITE         = "#ffffff"
GRAY_BG       = "#f8f9fa"

# ---------------------------------------------------------------------------
# Typography constants (match portfolio's PlayfairDisplay usage)
# ---------------------------------------------------------------------------
FONT_HEADING  = "PlayfairDisplay-Bold"
FONT_SUBHEAD  = "PlayfairDisplay-SemiBold"
FONT_BODY     = "PlayfairDisplay"
FONT_ITALIC   = "PlayfairDisplay-Italic"
FONT_MEDIUM   = "PlayfairDisplay-Medium"

SIZE_DISPLAY  = 48   # hero / app-name
SIZE_H1       = 32
SIZE_H2       = 24
SIZE_H3       = 20
SIZE_BODY     = 16
SIZE_CAPTION  = 14
SIZE_SMALL    = 12

BORDER_RADIUS = 10
CARD_SHADOW = ft.BoxShadow(
    spread_radius=1,
    blur_radius=10,
    color=ft.colors.with_opacity(0.12, DARK_NAVY),
    offset=ft.Offset(2, 2),
)


def get_theme() -> ft.Theme:
    return ft.Theme(
        font_family=FONT_BODY,
        color_scheme=ft.ColorScheme(
            primary=NAVY,
            secondary=LAVENDER,
            surface=WHITE,
            background=GRAY_BG,
        ),
        # FIX: enable Material 3 for correct component styling
        use_material3=True,
    )


def create_app_header() -> ft.Column:
    return ft.Column(
        controls=[
            ft.Text(
                "VOXURE",
                size=SIZE_DISPLAY,
                weight=ft.FontWeight.BOLD,
                font_family=FONT_HEADING,   # FIX: was missing font_family
                color=NAVY,
                spans=[
                    ft.TextSpan(
                        "™",
                        ft.TextStyle(
                            size=SIZE_SMALL,
                            color=NAVY,
                            weight=ft.FontWeight.NORMAL,
                            font_family=FONT_BODY,
                        ),
                    )
                ],
            ),
            ft.Text(
                "Your Personal AI Vocal Coach",
                size=SIZE_H3,
                font_family=FONT_MEDIUM,    # FIX: was missing font_family
                color=TEXT_LIGHT,
                weight=ft.FontWeight.W_300,
                text_align=ft.TextAlign.CENTER,
            ),
        ],
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=5,
    )


def create_placeholder_container(title_text: str, content_widget=None) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            [
                ft.Text(
                    title_text,
                    size=SIZE_H3,
                    font_family=FONT_SUBHEAD,
                    color=NAVY,
                ),
                ft.Divider(color=LAVENDER),
                content_widget if content_widget else ft.Container(height=5),
            ]
        ),
        padding=15,
        bgcolor=ft.colors.with_opacity(0.05, LAVENDER),
        border_radius=BORDER_RADIUS,
        margin=ft.margin.only(top=10),
        shadow=CARD_SHADOW,
    )


def on_hover_animation(e) -> None:
    """
    FIX: ElevatedButton does not have a top-level .shadow property.
    Scale is still valid on the button itself; we skip the shadow assignment
    since ButtonStyle.shadow would require rebuilding the whole style object.
    The scale + subtle background change gives enough feedback.
    """
    is_hovering = e.data == "true"
    e.control.scale = ft.Scale(1.05 if is_hovering else 1.0)
    e.control.update()
