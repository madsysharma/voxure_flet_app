"""
ui.py — Voxure design system (Flet 1.x).

The tokens below mirror the CSS variables and component styles of the
portfolio site (madhuri-sharma-portfolio/index.html):

* colours: --navy, --lavender, --peach, --light-lavender, --dark-navy,
  --text-primary, --text-light, --white, --gray-bg
* typography: 'Aptos' first, 'Inter' as the open-licence fallback, body text
  at 16 px / weight 400, card titles 1.5 rem / 600, section titles 3 rem / 700
  with a navy → lavender gradient, small uppercase labels with letter spacing
* surfaces: a 135° navy → lavender → peach page gradient, white 95 % content
  sections, square white cards with a 1 px rgba(0,0,0,.05) border that lift on
  hover, square outlined buttons and gradient "primary" buttons.

Aptos is a Microsoft font and cannot be redistributed, so the app bundles
Inter.  If Aptos .ttf files are dropped into ``src/assets/fonts`` they are
picked up automatically (see ``FONT_FILES``).

All helpers here are UI-only; they hold no app state.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Iterable, Optional

import flet as ft

# ---------------------------------------------------------------------------
# Colour tokens (portfolio :root variables)
# ---------------------------------------------------------------------------
NAVY = "#1e3a5f"
LAVENDER = "#b19cd9"
PEACH = "#ffb6a3"
LIGHT_LAVENDER = "#e6defc"
DARK_NAVY = "#0f1f35"
TEXT_PRIMARY = "#2c3e50"
TEXT_LIGHT = "#6c757d"
WHITE = "#ffffff"
GRAY_BG = "#f8f9fa"

# Semantic colours derived from the palette (used for status feedback)
SUCCESS = "#2e7d5b"
WARNING = "#b4691f"
ERROR = "#b3261e"
CARD_BORDER = ft.Colors.with_opacity(0.05, "#000000")

# ---------------------------------------------------------------------------
# Typography
# ---------------------------------------------------------------------------
_ASSETS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"
)

# weight -> candidate font files (relative to the assets dir), first match wins
FONT_FILES: dict[str, list[tuple[str, str]]] = {
    "regular": [("Aptos", "fonts/Aptos.ttf"), ("Inter", "fonts/Inter-Regular.ttf")],
    "light": [("Aptos Light", "fonts/Aptos-Light.ttf"), ("Inter Light", "fonts/Inter-Light.ttf")],
    "medium": [("Aptos SemiBold", "fonts/Aptos-SemiBold.ttf"), ("Inter Medium", "fonts/Inter-Medium.ttf")],
    "semibold": [("Aptos SemiBold", "fonts/Aptos-SemiBold.ttf"), ("Inter SemiBold", "fonts/Inter-SemiBold.ttf")],
    "bold": [("Aptos Bold", "fonts/Aptos-Bold.ttf"), ("Inter Bold", "fonts/Inter-Bold.ttf")],
}


def _resolve_fonts() -> tuple[dict[str, str], dict[str, str]]:
    """Return (page.fonts mapping, weight -> family name)."""
    fonts: dict[str, str] = {}
    families: dict[str, str] = {}
    for weight, candidates in FONT_FILES.items():
        for family, rel_path in candidates:
            if os.path.exists(os.path.join(_ASSETS_DIR, rel_path)):
                fonts[family] = rel_path
                families[weight] = family
                break
        else:
            # Nothing bundled: let Flutter fall back to the platform font.
            families[weight] = ""
    return fonts, families


PAGE_FONTS, _FAMILY = _resolve_fonts()
FONT_BODY = _FAMILY["regular"] or None
FONT_LIGHT = _FAMILY["light"] or FONT_BODY
FONT_MEDIUM = _FAMILY["medium"] or FONT_BODY
FONT_SEMIBOLD = _FAMILY["semibold"] or FONT_BODY
FONT_BOLD = _FAMILY["bold"] or FONT_BODY

# Sizes in logical px (portfolio rem values × 16)
SIZE_HERO = 64        # .hero-name (clamp 3–5.5 rem, sized for a desktop window)
SIZE_DISPLAY = 48     # .section-title 3 rem
SIZE_H1 = 32
SIZE_H2 = 24          # .card-title 1.5 rem
SIZE_H3 = 19          # .skill-group h3 1.2 rem
SIZE_SUBTITLE = 22    # .hero-title 1.4 rem, weight 300, letter-spacing 2px
SIZE_BODY = 16        # body 1 rem
SIZE_SMALL = 14       # .skill-tag 0.9 rem
SIZE_CAPTION = 13     # .card-date 0.85 rem, uppercase, letter-spacing 1px

CONTENT_MAX_WIDTH = 1100

_WEIGHT_FAMILY = {
    ft.FontWeight.W_300: FONT_LIGHT,
    ft.FontWeight.NORMAL: FONT_BODY,
    ft.FontWeight.W_400: FONT_BODY,
    ft.FontWeight.W_500: FONT_MEDIUM,
    ft.FontWeight.W_600: FONT_SEMIBOLD,
    ft.FontWeight.BOLD: FONT_BOLD,
    ft.FontWeight.W_700: FONT_BOLD,
}


def family_for(weight: Optional[ft.FontWeight]) -> Optional[str]:
    return _WEIGHT_FAMILY.get(weight or ft.FontWeight.NORMAL, FONT_BODY)


def text(
    value: str,
    size: float = SIZE_BODY,
    weight: ft.FontWeight = ft.FontWeight.NORMAL,
    color: str = TEXT_PRIMARY,
    letter_spacing: Optional[float] = None,
    upper: bool = False,
    **kwargs: Any,
) -> ft.Text:
    """A Text that uses the static font file matching ``weight``."""
    style = ft.TextStyle(letter_spacing=letter_spacing) if letter_spacing else None
    return ft.Text(
        value.upper() if upper else value,
        size=size,
        weight=weight,
        color=color,
        font_family=family_for(weight),
        style=style,
        **kwargs,
    )


def text_style(
    size: float = SIZE_BODY,
    weight: ft.FontWeight = ft.FontWeight.NORMAL,
    color: Optional[str] = None,
) -> ft.TextStyle:
    return ft.TextStyle(
        size=size, weight=weight, color=color, font_family=family_for(weight)
    )


def gradient_text(
    value: str,
    size: float = SIZE_DISPLAY,
    weight: ft.FontWeight = ft.FontWeight.BOLD,
    colors: Iterable[str] = (NAVY, LAVENDER),
    letter_spacing: Optional[float] = None,
    text_align: ft.TextAlign = ft.TextAlign.LEFT,
) -> ft.ShaderMask:
    """Gradient-filled text, like the portfolio's .section-title / .hero-name."""
    return ft.ShaderMask(
        content=text(
            value,
            size=size,
            weight=weight,
            color=WHITE,
            letter_spacing=letter_spacing,
            text_align=text_align,
        ),
        blend_mode=ft.BlendMode.SRC_IN,
        shader=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=list(colors),
        ),
    )


def get_theme() -> ft.Theme:
    return ft.Theme(
        font_family=FONT_BODY,
        use_material3=True,
        color_scheme=ft.ColorScheme(
            primary=NAVY,
            on_primary=WHITE,
            secondary=LAVENDER,
            on_secondary=DARK_NAVY,
            tertiary=PEACH,
            surface=WHITE,
            on_surface=TEXT_PRIMARY,
            error=ERROR,
        ),
        divider_color=LIGHT_LAVENDER,
    )


# ---------------------------------------------------------------------------
# Thread / event-loop helpers
# ---------------------------------------------------------------------------
def call_on_ui(page: ft.Page, fn: Callable[..., Any], *args: Any) -> None:
    """
    Run ``fn(*args)`` on the page's event loop.

    Flet 1.x pushes control patches through an asyncio queue, so updates made
    from worker threads must be handed to the loop.  Errors are swallowed when
    the control has already been removed (the user navigated away).
    """

    def _safe() -> None:
        try:
            fn(*args)
        except RuntimeError:
            # "Control must be added to the page first" — view was replaced.
            pass

    try:
        loop = page.loop
    except RuntimeError:
        return  # session already destroyed
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is loop:
        _safe()
    elif not loop.is_closed():
        loop.call_soon_threadsafe(_safe)


def safe_update(*controls: ft.Control) -> None:
    for c in controls:
        try:
            c.update()
        except RuntimeError:
            pass


def show_message(page: ft.Page, message: str, error: bool = False) -> None:
    page.show_dialog(
        ft.SnackBar(
            content=text(message, color=WHITE, size=SIZE_SMALL),
            bgcolor=ERROR if error else NAVY,
            behavior=ft.SnackBarBehavior.FLOATING,
            show_close_icon=True,
        )
    )


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def card(
    content: ft.Control,
    on_click: Optional[Callable[..., Any]] = None,
    padding: float = 32,
    expand: Any = None,
    col: Any = None,
    bgcolor: str = WHITE,
    width: Optional[float] = None,
) -> ft.Container:
    """Square white card with a hairline border; lifts on hover if clickable."""
    container = ft.Container(
        content=content,
        bgcolor=bgcolor,
        padding=padding,
        border=ft.Border.all(1, CARD_BORDER),
        on_click=on_click,
        expand=expand,
        width=width,
        offset=ft.Offset(0, 0),
        animate_offset=ft.Animation(300, ft.AnimationCurve.EASE),
        animate=ft.Animation(300, ft.AnimationCurve.EASE),
    )
    if col is not None:
        container.col = col
    if on_click is not None:
        container.on_hover = _card_hover
    return container


def _card_hover(e: ft.Event) -> None:
    hovering = e.data in (True, "true")
    c = e.control
    c.offset = ft.Offset(0, -0.02) if hovering else ft.Offset(0, 0)
    c.shadow = (
        ft.BoxShadow(
            blur_radius=40,
            spread_radius=0,
            color=ft.Colors.with_opacity(0.1, "#000000"),
            offset=ft.Offset(0, 20),
        )
        if hovering
        else None
    )
    c.update()


def primary_button(
    label: str,
    on_click: Optional[Callable[..., Any]] = None,
    icon: Optional[ft.IconData] = None,
    disabled: bool = False,
    width: Optional[float] = None,
) -> ft.Container:
    """Gradient button (portfolio .hero-link.primary)."""
    row = ft.Row(
        [
            *( [ft.Icon(icon, color=WHITE, size=18)] if icon else [] ),
            text(label, color=WHITE, weight=ft.FontWeight.W_500),
        ],
        tight=True,
        spacing=8,
        alignment=ft.MainAxisAlignment.CENTER,
    )
    btn = ft.Container(
        content=row,
        padding=ft.Padding.symmetric(horizontal=32, vertical=13),
        gradient=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=[NAVY, LAVENDER],
        ),
        on_click=on_click,
        ink=True,
        width=width,
        disabled=disabled,
        opacity=0.45 if disabled else 1.0,
        offset=ft.Offset(0, 0),
        animate_offset=ft.Animation(300, ft.AnimationCurve.EASE),
        animate_opacity=ft.Animation(200, ft.AnimationCurve.EASE),
    )
    btn.on_hover = _primary_hover
    return btn


def set_button_enabled(btn: ft.Container, enabled: bool) -> None:
    btn.disabled = not enabled
    btn.opacity = 1.0 if enabled else 0.45
    safe_update(btn)


def _primary_hover(e: ft.Event) -> None:
    c = e.control
    if c.disabled:
        return
    hovering = e.data in (True, "true")
    c.offset = ft.Offset(0, -0.05) if hovering else ft.Offset(0, 0)
    c.shadow = (
        ft.BoxShadow(
            blur_radius=30,
            color=ft.Colors.with_opacity(0.3, LAVENDER),
            offset=ft.Offset(0, 10),
        )
        if hovering
        else None
    )
    c.update()


def outline_button(
    label: str,
    on_click: Optional[Callable[..., Any]] = None,
    icon: Optional[ft.IconData] = None,
    color: str = NAVY,
    disabled: bool = False,
) -> ft.OutlinedButton:
    """Square outlined button (portfolio .hero-link) that fills on hover."""
    return ft.OutlinedButton(
        content=label,
        icon=icon,
        on_click=on_click,
        disabled=disabled,
        style=ft.ButtonStyle(
            color={ft.ControlState.HOVERED: WHITE, ft.ControlState.DEFAULT: color},
            icon_color={ft.ControlState.HOVERED: WHITE, ft.ControlState.DEFAULT: color},
            bgcolor={ft.ControlState.HOVERED: color, ft.ControlState.DEFAULT: ft.Colors.TRANSPARENT},
            side=ft.BorderSide(2, color),
            shape=ft.RoundedRectangleBorder(radius=0),
            padding=ft.Padding.symmetric(horizontal=28, vertical=16),
            text_style=text_style(SIZE_BODY, ft.FontWeight.W_500),
        ),
    )


def tag(value: str, selected: bool = False) -> ft.Container:
    """Portfolio .skill-tag."""
    return ft.Container(
        content=text(
            value,
            size=SIZE_SMALL,
            color=WHITE if selected else TEXT_PRIMARY,
        ),
        padding=ft.Padding.symmetric(horizontal=16, vertical=6),
        gradient=(
            ft.LinearGradient(colors=[LAVENDER, PEACH]) if selected else None
        ),
        bgcolor=None if selected else GRAY_BG,
    )


def label(value: str, color: str = TEXT_LIGHT) -> ft.Text:
    """Portfolio .card-date: small uppercase label."""
    return text(value, size=SIZE_CAPTION, color=color, upper=True, letter_spacing=1)


def section_header(title: str, subtitle: Optional[str] = None) -> ft.Column:
    controls: list[ft.Control] = [gradient_text(title, size=SIZE_H1 + 4)]
    if subtitle:
        controls.append(text(subtitle, size=SIZE_BODY + 1, color=TEXT_LIGHT))
    return ft.Column(controls, spacing=6)


def accent_bar(width: float = 60) -> ft.Container:
    """Lavender → peach underline (portfolio .skill-group h3::after)."""
    return ft.Container(
        width=width,
        height=3,
        gradient=ft.LinearGradient(colors=[LAVENDER, PEACH]),
    )


def subheading(value: str) -> ft.Column:
    return ft.Column(
        [text(value, size=SIZE_H3, weight=ft.FontWeight.W_600, color=NAVY), accent_bar()],
        spacing=6,
    )


def text_field(label_text: str, **kwargs: Any) -> ft.TextField:
    return ft.TextField(
        label=label_text,
        border_color=ft.Colors.with_opacity(0.25, NAVY),
        focused_border_color=LAVENDER,
        border_radius=0,
        text_style=text_style(SIZE_BODY),
        label_style=text_style(SIZE_BODY, color=TEXT_LIGHT),
        cursor_color=NAVY,
        **kwargs,
    )


def dropdown(label_text: str, options: Iterable[tuple[str, str]], **kwargs: Any) -> ft.Dropdown:
    return ft.Dropdown(
        label=label_text,
        options=[ft.DropdownOption(key=k, text=t) for k, t in options],
        border_color=ft.Colors.with_opacity(0.25, NAVY),
        focused_border_color=LAVENDER,
        border_radius=0,
        text_style=text_style(SIZE_BODY),
        label_style=text_style(SIZE_BODY, color=TEXT_LIGHT),
        **kwargs,
    )


def score_color(value: float) -> str:
    if value >= 0.75:
        return SUCCESS
    if value >= 0.5:
        return NAVY
    if value >= 0.25:
        return WARNING
    return ERROR


def score_bar(name: str, value: Optional[float], caption: str = "") -> ft.Column:
    """Labelled 0–1 progress bar used for vocal-quality scores."""
    if value is None:
        bar: ft.Control = text("Not assessed", size=SIZE_SMALL, color=TEXT_LIGHT)
        pct = ""
    else:
        v = max(0.0, min(1.0, float(value)))
        bar = ft.ProgressBar(
            value=v,
            color=score_color(v),
            bgcolor=LIGHT_LAVENDER,
            bar_height=8,
            border_radius=0,
        )
        pct = f"{round(v * 100)}%"
    return ft.Column(
        [
            ft.Row(
                [
                    text(name, size=SIZE_SMALL, weight=ft.FontWeight.W_500),
                    text(f"{caption}  {pct}".strip(), size=SIZE_SMALL, color=TEXT_LIGHT),
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            ),
            bar,
        ],
        spacing=4,
    )


def brand_title() -> ft.Text:
    """Portfolio .navbar-brand: uppercase, 600, letter-spacing .5px."""
    return text(
        "Voxure", size=18, weight=ft.FontWeight.W_600, color=NAVY, upper=True, letter_spacing=0.5
    )


def page_background() -> ft.BoxDecoration:
    """135° navy → lavender → peach gradient (portfolio body background)."""
    return ft.BoxDecoration(
        gradient=ft.LinearGradient(
            begin=ft.Alignment.TOP_LEFT,
            end=ft.Alignment.BOTTOM_RIGHT,
            colors=[NAVY, LAVENDER, PEACH],
        )
    )


def scaffold(
    route: str,
    body: list[ft.Control],
    title: Optional[str] = None,
    actions: Optional[list[ft.Control]] = None,
    show_appbar: bool = True,
) -> ft.View:
    """
    Standard screen: frosted white app bar + a white 95 % "section" panel on
    the gradient background, centred with a max content width.
    """
    section = ft.Container(
        content=ft.Column(body, spacing=24, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
        bgcolor=ft.Colors.with_opacity(0.95, WHITE),
        padding=ft.Padding.symmetric(horizontal=40, vertical=36),
        max_width=CONTENT_MAX_WIDTH,
    )
    appbar = None
    if show_appbar:
        appbar = ft.AppBar(
            title=ft.Row(
                [brand_title(), *( [text("·  " + title, size=SIZE_SMALL + 1, color=TEXT_LIGHT)] if title else [] )],
                spacing=12,
            ),
            bgcolor=ft.Colors.with_opacity(0.98, WHITE),
            color=NAVY,
            elevation=0,
            actions=(actions or []) + [ft.Container(width=12)],
        )
    return ft.View(
        route=route,
        appbar=appbar,
        controls=[section],
        decoration=page_background(),
        bgcolor=ft.Colors.TRANSPARENT,  # let the gradient decoration show through
        scroll=ft.ScrollMode.AUTO,
        padding=ft.Padding.symmetric(horizontal=20, vertical=32),
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
    )


def empty_state(icon: ft.IconData, message: str, action: Optional[ft.Control] = None) -> ft.Container:
    return ft.Container(
        content=ft.Column(
            [
                ft.Icon(icon, size=48, color=LAVENDER),
                text(message, color=TEXT_LIGHT, text_align=ft.TextAlign.CENTER),
                *([action] if action else []),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=14,
        ),
        padding=40,
        alignment=ft.Alignment.CENTER,
    )
