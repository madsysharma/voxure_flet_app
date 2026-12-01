"""
Voxure — AI vocal coach (Flet 1.x entry point).

App flow (see the project deck, "Voxure: app flow"):

    /                  Landing animation
    /users             Pick an existing profile or create one
    /create_user       Create a new profile (name, age, singer type, genres, goals…)
    /home              User's home page
    /edit_profile      Edit the current profile
    /coaching          Get vocal coaching & critique: choose live or pre-recorded
    /coaching/live     Live recording screen (camera + microphone)
    /coaching/upload   Pre-recorded video analysis
    /journal           Progress journal (history + trends)
    /journal/entry     One journal entry

Each route rebuilds the full view stack (e.g. /coaching/live → home, coaching,
live) so the app-bar back arrow and ``on_view_pop`` behave like the flow
diagram.  Legacy routes /main and /journal_entry are still accepted.
"""

from __future__ import annotations

import os
import secrets
import traceback

import flet as ft

from app import (
    coaching_screen,
    data_manager,
    home_screen,
    journal,
    live_screen,
    splash_screen,
    state,
    ui,
    upload_screen,
    user_onboarding,
)

ROUTE_ALIASES = {"/main": "/home", "/journal_entry": "/journal/entry", "": "/"}

# route -> (parent route or None, builder, requires a selected profile)
ROUTES = {
    "/": (None, splash_screen.create_splash_screen, False),
    "/users": (None, user_onboarding.create_user_selection_screen, False),
    "/create_user": ("/users", user_onboarding.create_user_creation_screen, False),
    "/home": (None, home_screen.create_home_screen, True),
    "/edit_profile": ("/home", user_onboarding.create_profile_edit_screen, True),
    "/coaching": ("/home", coaching_screen.create_coaching_screen, True),
    "/coaching/live": ("/coaching", live_screen.create_live_screen, True),
    "/coaching/upload": ("/coaching", upload_screen.create_upload_screen, True),
    "/journal": ("/home", journal.create_journal_screen, True),
    "/journal/entry": ("/journal", journal.create_journal_entry_screen, True),
}


def _route_chain(route: str) -> list[str]:
    chain = []
    while route is not None:
        chain.insert(0, route)
        route = ROUTES[route][0]
    return chain


def _error_view(route: str, exc: BaseException) -> ft.View:
    traceback.print_exception(exc)
    return ui.scaffold(
        route,
        [
            ui.section_header("Something went wrong", "This screen could not be displayed."),
            ui.text(f"{type(exc).__name__}: {exc}", color=ui.ERROR, selectable=True),
            ui.outline_button("Back to profiles", lambda e: state.go(e.page, "/users")),
        ],
    )


def main(page: ft.Page) -> None:
    page.title = "Voxure - AI Vocal Coach"
    page.theme = ui.get_theme()
    page.theme_mode = ft.ThemeMode.LIGHT
    page.bgcolor = ui.GRAY_BG
    page.fonts = ui.PAGE_FONTS
    if not page.web:
        page.window.min_width = 900
        page.window.min_height = 680
        page.window.maximized = True

    def route_change(e=None) -> None:
        state.run_cleanups(page)
        route = (page.route or "/").split("?")[0]
        route = ROUTE_ALIASES.get(route, route)
        if route not in ROUTES:
            route = "/"

        if ROUTES[route][2] and state.current_user(page) is None:
            # Protected screen without a profile (e.g. after a restart):
            # send the user to the profile picker.
            route = "/users"
            page.navigate(route)

        page.views.clear()
        for r in _route_chain(route):
            try:
                page.views.append(ROUTES[r][1](page))
            except Exception as exc:  # show the error instead of a blank window
                page.views.append(_error_view(r, exc))
        page.update()

    async def view_pop(e: ft.ViewPopEvent) -> None:
        route = (e.route or "").split("?")[0]
        route = ROUTE_ALIASES.get(route, route)
        parent = ROUTES.get(route, (None,))[0]
        await page.push_route(parent or "/users")

    page.on_route_change = route_change
    page.on_view_pop = view_pop
    route_change()


if __name__ == "__main__":
    # Signed upload URLs (used by the web build to upload videos) need a key.
    os.environ.setdefault("FLET_SECRET_KEY", secrets.token_hex(16))
    ft.run(
        main,
        assets_dir="assets",
        upload_dir=os.path.join(data_manager.temp_dir(), "uploads"),
    )
