import flet as ft
import time
import math
import threading
from . import ui

def create_splash_screen(page: ft.Page):
    # Create concentric circles that pulse outward
    def animate_concentric_circles():
        start_time = time.time()
        while True:
            now = time.time()
            elapsed = now - start_time
            if elapsed > 6.0:  # Animation duration
                break

            # Update circle opacities with pulsing effect
            pulse = (math.sin(elapsed * 3) + 1) / 2  # Oscillate between 0.0 and 1.0
            for i, circle in enumerate(concentric_circles):
                delay = i * 0.15  # Stagger the pulse effect
                circle_pulse = max(0.2, pulse - delay * 0.1)
                circle.border = ft.border.all(
                    width=2,
                    color=ft.colors.with_opacity(circle_pulse, ui.NAVY)
                )

            page.update()
            time.sleep(0.033)  # 30 FPS for smooth animation

        # Navigate to next screen
        page.go("/users")

    # Create the microphone design
    def create_microphone():
        # Microphone head (grille)
        mic_head = ft.Container(
            width=60,
            height=80,
            bgcolor=ui.DARK_NAVY,
            border_radius=30,
            border=ft.border.all(3, ui.NAVY),
            content=ft.Column([
                ft.Container(height=8),  # Top spacing
                # Grille lines
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=4),
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=4),
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=4),
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=4),
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=4),
                ft.Container(width=45, height=2, bgcolor=ui.LAVENDER, border_radius=1),
                ft.Container(height=8),  # Bottom spacing
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER),
            alignment=ft.alignment.center
        )

        # Microphone body/handle
        mic_body = ft.Container(
            width=35,
            height=60,
            bgcolor=ui.NAVY,
            border_radius=3,
            border=ft.border.all(2, ui.LAVENDER),
            alignment=ft.alignment.center
        )

        # Main microphone container
        microphone = ft.Container(
            width=70,
            height=160,
            content=ft.Column([
                mic_head,
                mic_body,
            ], alignment=ft.MainAxisAlignment.CENTER, horizontal_alignment=ft.CrossAxisAlignment.CENTER, spacing=0),
            alignment=ft.alignment.center
        )

        return microphone

    # Create concentric circles
    circle_sizes = [180, 220, 260, 300, 340, 380]
    concentric_circles = []

    for size in circle_sizes:
        circle = ft.Container(
            width=size,
            height=size,
            bgcolor="transparent",
            border_radius=size // 2,
            border=ft.border.all(width=2, color=ft.colors.with_opacity(0.4, ui.NAVY)),
            alignment=ft.alignment.center
        )
        concentric_circles.append(circle)

    # Text elements
    voxure_text = ft.Text(
        "Voxure",
        size=50,
        weight=ft.FontWeight.BOLD,
        color=ui.NAVY,
        opacity=0,
        animate_opacity=ft.Animation(500, "easeInOut"),
    )
    tagline_text = ft.Text(
        "Your voice, your choice.",
        size=24,
        color=ui.LAVENDER,
        opacity=0,
        animate_opacity=ft.Animation(500, "easeInOut"),
    )

    # Fade in text sequence
    def fade_in_sequence():
        time.sleep(0.5)
        voxure_text.opacity = 1
        page.update()
        time.sleep(0.7)
        tagline_text.opacity = 1
        page.update()

    # Start animations
    threading.Thread(target=fade_in_sequence, daemon=True).start()
    threading.Thread(target=animate_concentric_circles, daemon=True).start()

    # Create the centered design with concentric circles
    microphone = create_microphone()

    # Stack all circles with the microphone in the center
    circle_stack = ft.Stack(
        controls=[
            *reversed(concentric_circles),
            microphone
        ],
        alignment=ft.alignment.center
    )

    splash_content = ft.Container(
        content=ft.Column([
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
        spacing=15),
        alignment=ft.alignment.center,
        expand=True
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
        ]
    )
