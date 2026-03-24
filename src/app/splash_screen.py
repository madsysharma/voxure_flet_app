import flet as ft
import time
import math
import threading
from . import ui


def create_splash_screen(page: ft.Page) -> ft.View:
    # Guard against multiple simultaneous animation threads when the route is
    # revisited (e.g. via page.go("/")).
    _stop_event = threading.Event()

    def animate_concentric_circles():
        start_time = time.time()
        while not _stop_event.is_set():
            elapsed = time.time() - start_time
            if elapsed > 6.0:
                break
            pulse = (math.sin(elapsed * 3) + 1) / 2
            for i, circle in enumerate(concentric_circles):
                delay = i * 0.15
                alpha = max(0.15, pulse - delay * 0.1)
                circle.border = ft.border.all(
                    width=2,
                    color=ft.colors.with_opacity(alpha, ui.NAVY),
                )
            try:
                page.update()
            except Exception:
                break
            time.sleep(0.033)

        if not _stop_event.is_set():
            _stop_event.set()
            try:
                page.go("/users")
            except Exception:
                pass

    # ------------------------------------------------------------------ mic
    def create_microphone() -> ft.Container:
        grille_lines = [
            ft.Container(height=8),
            *[
                item
                for _ in range(6)
                for item in (
                    ft.Container(width=45, height=2,
                                 bgcolor=ui.LAVENDER, border_radius=1),
                    ft.Container(height=4),
                )
            ],
            ft.Container(height=8),
        ]
        mic_head = ft.Container(
            width=60, height=80,
            bgcolor=ui.DARK_NAVY,
            border_radius=30,
            border=ft.border.all(3, ui.NAVY),
            content=ft.Column(
                grille_lines,
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            alignment=ft.alignment.center,
        )
        mic_body = ft.Container(
            width=35, height=60,
            bgcolor=ui.NAVY,
            border_radius=3,
            border=ft.border.all(2, ui.LAVENDER),
            alignment=ft.alignment.center,
        )
        return ft.Container(
            width=70, height=160,
            content=ft.Column(
                [mic_head, mic_body],
                alignment=ft.MainAxisAlignment.CENTER,
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=0,
            ),
            alignment=ft.alignment.center,
        )

    # ------------------------------------------------------- concentric rings
    circle_sizes = [180, 220, 260, 300, 340, 380]
    concentric_circles = [
        ft.Container(
            width=size, height=size,
            bgcolor="transparent",
            border_radius=size // 2,
            border=ft.border.all(width=2,
                                 color=ft.colors.with_opacity(0.35, ui.NAVY)),
            alignment=ft.alignment.center,
        )
        for size in circle_sizes
    ]

    # ----------------------------------------------------------------- texts
    voxure_text = ft.Text(
        "Voxure",
        size=ui.SIZE_DISPLAY,
        weight=ft.FontWeight.BOLD,
        font_family=ui.FONT_HEADING,        # FIX: apply brand font
        color=ui.NAVY,
        opacity=0,
        animate_opacity=ft.Animation(500, "easeInOut"),
    )
    tagline_text = ft.Text(
        "Your voice, your choice.",
        size=ui.SIZE_H2,
        font_family=ui.FONT_ITALIC,         # FIX: apply italic variant
        color=ui.LAVENDER,
        opacity=0,
        animate_opacity=ft.Animation(500, "easeInOut"),
    )

    def fade_in_sequence():
        time.sleep(0.5)
        try:
            voxure_text.opacity = 1
            page.update()
            time.sleep(0.7)
            tagline_text.opacity = 1
            page.update()
        except Exception:
            pass

    threading.Thread(target=fade_in_sequence, daemon=True).start()
    threading.Thread(target=animate_concentric_circles, daemon=True).start()

    # FIX: Stack must have its largest circle first (drawn behind) so the
    # reversed order is correct, and the microphone sits on top.
    circle_stack = ft.Stack(
        controls=[*reversed(concentric_circles), create_microphone()],
        alignment=ft.alignment.center,
        # FIX: give the stack a fixed size so children are properly centred
        width=circle_sizes[-1],
        height=circle_sizes[-1],
    )

    splash_content = ft.Container(
        content=ft.Column(
            [
                ft.Container(height=20),
                circle_stack,
                ft.Container(height=40),
                voxure_text,
                tagline_text,
                ft.Container(height=20),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True,
            spacing=15,
        ),
        alignment=ft.alignment.center,
        expand=True,
    )

    return ft.View(
        "/",
        controls=[
            ft.Container(
                content=splash_content,
                alignment=ft.alignment.center,
                expand=True,
                bgcolor=ui.GRAY_BG,
            )
        ],
        bgcolor=ui.GRAY_BG,
    )
