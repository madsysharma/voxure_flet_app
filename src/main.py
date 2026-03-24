import flet as ft
from app import main_screen, ui, splash_screen, user_onboarding, journal


def main(page: ft.Page):
    page.title = "Voxure - AI Vocal Coach"
    page.theme = ui.get_theme()
    page.bgcolor = ui.GRAY_BG
    page.vertical_alignment = ft.MainAxisAlignment.START
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    # FIX: page.window_maximized is deprecated in Flet 0.23+; use page.window.maximized
    page.window.maximized = True

    # FIX: Aptos URL pointed to a private repo (403).  Register the bundled
    # PlayfairDisplay fonts instead and keep Aptos as an alias so the theme
    # font_family still resolves.
    page.fonts = {
        "PlayfairDisplay":          "PlayfairDisplay-Regular.ttf",
        "PlayfairDisplay-Bold":     "PlayfairDisplay-Bold.ttf",
        "PlayfairDisplay-SemiBold": "PlayfairDisplay-SemiBold.ttf",
        "PlayfairDisplay-Italic":   "PlayfairDisplay-Italic.ttf",
        "PlayfairDisplay-Medium":   "PlayfairDisplay-Medium.ttf",
        # Aptos alias keeps the theme font_family declaration working
        "Aptos": "PlayfairDisplay-Regular.ttf",
    }

    def view_pop(e):
        """Handle back-button / pop navigation — was entirely missing."""
        page.views.pop()
        top_view = page.views[-1] if page.views else None
        if top_view:
            page.go(top_view.route)

    def route_change(route):
        page.views.clear()
        if page.route == "/main":
            main_content = main_screen.create_main_screen(page)
            page.views.append(
                ft.View(
                    "/main",
                    [main_content],
                    bgcolor=ui.GRAY_BG,
                    padding=20,
                )
            )
        elif page.route == "/users":
            page.views.append(user_onboarding.create_user_selection_screen(page))
        elif page.route == "/create_user":
            page.views.append(user_onboarding.create_user_creation_screen(page))
        elif page.route == "/journal":
            page.views.append(journal.create_journal_screen(page))
        elif page.route == "/journal_entry":
            page.views.append(journal.create_journal_entry_screen(page))
        else:
            # FIX: covers both "/" and "" (empty initial route)
            page.views.append(splash_screen.create_splash_screen(page))
        page.update()

    page.on_route_change = route_change
    # FIX: wire up the missing view_pop handler so back-navigation works
    page.on_view_pop = view_pop
    # FIX: ensure we always land on a valid route even if page.route is ""
    page.go(page.route or "/")


if __name__ == "__main__":
    ft.app(target=main, assets_dir="assets")
