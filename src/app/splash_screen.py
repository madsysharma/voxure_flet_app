"""
splash_screen.py — landing animation.

Fixes vs. the previous version:
  * The pulse used a background thread that rebuilt six borders and called
    page.update() ~30 times a second (and kept running after navigation).
    It now toggles implicit scale/opacity animations from an asyncio task a
    few times a second, and stops as soon as the route changes.
  * Navigation to the profile picker happens only if the user is still on
    the splash route, and a click anywhere skips the wait.
  * Uses Flet 1.x APIs (ft.Border, ft.Alignment, page.run_task, push_route).
"""

from __future__ import annotations

import asyncio

import flet as ft

from . import state, ui

SPLASH_SECONDS = 4.0


def _microphone() -> ft.Container:
    grille = [
        item
        for _ in range(6)
        for item in (
            ft.Container(width=40, height=2, bgcolor=ui.LAVENDER),
            ft.Container(height=5),
        )
    ]
    head = ft.Container(
        width=60,
        height=80,
        bgcolor=ui.DARK_NAVY,
        border_radius=30,
        border=ft.Border.all(3, ui.NAVY),
        content=ft.Column(
            grille,
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=0,
        ),
        alignment=ft.Alignment.CENTER,
    )
    body = ft.Container(
        width=34, height=58, bgcolor=ui.NAVY, border=ft.Border.all(2, ui.LAVENDER)
    )
    return ft.Container(
        width=70,
        height=150,
        content=ft.Column(
            [head, body],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=0,
        ),
        alignment=ft.Alignment.CENTER,
    )


def create_splash_screen(page: ft.Page) -> ft.View:
    sizes = [180, 220, 260, 300, 340, 380]
    ring_colors = [ui.NAVY, ui.NAVY, ui.LAVENDER, ui.LAVENDER, ui.PEACH, ui.PEACH]
    rings = [
        ft.Container(
            width=s,
            height=s,
            border_radius=s / 2,
            border=ft.Border.all(2, color),
            opacity=0.25,
            scale=1.0,
            animate_opacity=ft.Animation(700, ft.AnimationCurve.EASE_IN_OUT),
            animate_scale=ft.Animation(700, ft.AnimationCurve.EASE_IN_OUT),
        )
        for s, color in zip(sizes, ring_colors)
    ]
    rings_stack = ft.Stack(
        [*reversed(rings), _microphone()],
        alignment=ft.Alignment.CENTER,
        width=sizes[-1],
        height=sizes[-1],
    )

    title = ui.gradient_text(
        "Voxure",
        size=ui.SIZE_HERO,
        colors=(ui.NAVY, ui.LAVENDER, ui.PEACH),
        letter_spacing=-2,
    )
    title_wrap = ft.Container(
        title, opacity=0, animate_opacity=ft.Animation(600, ft.AnimationCurve.EASE_IN_OUT)
    )
    tagline = ft.Container(
        ui.text(
            "Your voice, your choice.",
            size=ui.SIZE_SUBTITLE,
            weight=ft.FontWeight.W_300,
            color=ui.TEXT_LIGHT,
            letter_spacing=2,
        ),
        opacity=0,
        animate_opacity=ft.Animation(600, ft.AnimationCurve.EASE_IN_OUT),
    )
    hint = ft.Container(
        ui.label("Click anywhere to continue"),
        opacity=0,
        animate_opacity=ft.Animation(600, ft.AnimationCurve.EASE_IN_OUT),
    )

    running = {"active": True}

    def stop() -> None:
        running["active"] = False

    state.register_cleanup(page, "splash", stop)

    def leave(_=None) -> None:
        if running["active"]:
            running["active"] = False
            state.go(page, "/users")

    async def animate() -> None:
        await asyncio.sleep(0.3)
        try:
            title_wrap.opacity = 1
            title_wrap.update()
            await asyncio.sleep(0.5)
            tagline.opacity = 1
            hint.opacity = 1
            ui.safe_update(tagline, hint)
            elapsed, step, phase = 0.8, 0.7, 0
            while running["active"] and elapsed < SPLASH_SECONDS:
                for i, ring in enumerate(rings):
                    on = (i + phase) % 2 == 0
                    ring.opacity = 0.9 if on else 0.25
                    ring.scale = 1.04 if on else 1.0
                ui.safe_update(*rings)
                phase += 1
                await asyncio.sleep(step)
                elapsed += step
        except RuntimeError:
            return  # view was removed
        if running["active"] and (page.route or "/") in ("/", ""):
            leave()

    page.run_task(animate)

    content = ft.Container(
        content=ft.Column(
            [rings_stack, ft.Container(height=24), title_wrap, tagline, ft.Container(height=12), hint],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=8,
        ),
        alignment=ft.Alignment.CENTER,
        expand=True,
        bgcolor=ft.Colors.with_opacity(0.95, ui.WHITE),
        on_click=leave,
    )
    return ft.View(
        route="/",
        controls=[content],
        padding=0,
        bgcolor=ui.WHITE,
    )
