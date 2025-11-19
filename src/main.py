import flet as ft
from app import main_screen, ui, splash_screen, user_onboarding, journal

def main(page: ft.Page):
    page.title = "Voxure - AI Vocal Coach"
    page.theme = ui.get_theme()
    page.bgcolor = ui.GRAY_BG
    page.vertical_alignment = ft.MainAxisAlignment.START
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER
    page.padding = 20
    page.window_maximized = True

    page.fonts = {
        "Aptos": "https://raw.githubusercontent.com/madsysharma/madhuri-sharma-portfolio/main/Aptos.ttf"
    }

    def route_change(route):
        page.views.clear()
        if page.route == "/main":
            main_content = main_screen.create_main_screen(page)
            page.views.append(
                ft.View(
                    "/main",
                    [main_content],
                    bgcolor=ui.GRAY_BG,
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
            page.views.append(splash_screen.create_splash_screen(page))
        page.update()

    page.on_route_change = route_change
    page.go(page.route)

if __name__ == "__main__":
    ft.app(target=main)
