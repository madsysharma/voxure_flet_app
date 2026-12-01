"""
upload_screen.py — "Pre-Recorded Video Analysis".

Fixes vs. the old upload flow on the main screen:
  * Flet 1.x FilePicker is a service with an awaitable ``pick_files()``;
    the old ``on_result`` callback / overlay pattern no longer exists.
  * In the web build files have no local path, so they are uploaded to the
    app's upload folder first (the old code crashed on ``path=None``).
  * The video is checked with OpenCV before analysis so unsupported files
    fail fast with a clear message.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, Optional

import cv2
import flet as ft

from . import analysis_panel, data_manager, state, ui

VIDEO_EXTENSIONS = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]


def _probe(path: str) -> Optional[Dict[str, Any]]:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        ok, _ = cap.read()
        if not ok:
            return None
        return {
            "duration": frames / fps if fps else 0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()


def create_upload_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    upload_state: Dict[str, Any] = {"done": None, "error": None}

    def on_upload(e: ft.FilePickerUploadEvent) -> None:
        # Must be attached when the service is created: Flet only forwards
        # events for handlers the client knew about at registration time.
        done = upload_state["done"]
        if done is None:
            return
        if e.error:
            upload_state["error"] = e.error
            done.set()
        elif e.progress is not None:
            upload_bar.value = e.progress
            ui.safe_update(upload_bar)
            if e.progress >= 1.0:
                done.set()

    picker = ft.FilePicker(on_upload=on_upload)
    form = analysis_panel.DetailsForm(user)
    chosen: Dict[str, Optional[str]] = {"path": None}

    file_label = ui.text("No video selected yet.", color=ui.TEXT_LIGHT)
    upload_bar = ft.ProgressBar(value=0, visible=False, color=ui.NAVY, bgcolor=ui.LIGHT_LAVENDER, border_radius=0)
    details_section = ft.Column(
        [ui.subheading("About this performance"), form.control],
        spacing=14,
        visible=False,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )

    def reset() -> None:
        chosen["path"] = None
        file_label.value = "No video selected yet."
        file_label.color = ui.TEXT_LIGHT
        details_section.visible = False
        ui.set_button_enabled(analyse_btn, False)
        panel.results.visible = False
        ui.safe_update(file_label, details_section, panel.control)

    panel = analysis_panel.AnalysisPanel(page, user, on_reset=reset)

    async def upload_web_file(f: ft.FilePickerFile) -> Optional[str]:
        """Browser builds: upload to the server's upload folder and return its path."""
        done = asyncio.Event()
        upload_state.update(done=done, error=None)
        safe_name = f"{user['id']}-{os.path.basename(f.name)}"
        upload_bar.visible = True
        ui.safe_update(upload_bar)
        await picker.upload([ft.FilePickerUploadFile(upload_url=page.get_upload_url(safe_name, 3600), id=f.id)])
        try:
            await asyncio.wait_for(done.wait(), timeout=3600)
        except asyncio.TimeoutError:
            upload_state["error"] = "timed out"
        upload_state["done"] = None
        upload_bar.visible = False
        ui.safe_update(upload_bar)
        if upload_state["error"]:
            ui.show_message(page, f"Upload failed: {upload_state['error']}", error=True)
            return None
        return os.path.join(data_manager.temp_dir(), "uploads", safe_name)

    async def pick(_=None) -> None:
        files = await picker.pick_files(
            dialog_title="Choose a performance video",
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=VIDEO_EXTENSIONS,
        )
        if not files:
            return
        f = files[0]
        path = f.path or await upload_web_file(f)
        if not path:
            return
        info = await asyncio.to_thread(_probe, path)
        if info is None:
            file_label.value = f"“{f.name}” could not be opened. Try an MP4 (H.264) file."
            file_label.color = ui.ERROR
            ui.safe_update(file_label)
            return
        chosen["path"] = path
        minutes, seconds = divmod(int(info["duration"]), 60)
        file_label.value = f"{f.name} · {minutes}:{seconds:02d} · {info['width']}×{info['height']}"
        file_label.color = ui.TEXT_PRIMARY
        details_section.visible = True
        if not form.song.value:
            form.song.value = os.path.splitext(f.name)[0].replace("_", " ")
        ui.set_button_enabled(analyse_btn, True)
        ui.safe_update(file_label, details_section)

    def analyse(_=None) -> None:
        if not chosen["path"]:
            ui.show_message(page, "Choose a video first.", error=True)
            return
        if panel.run(chosen["path"], form.values(), source="upload",
                     on_finished=lambda ok: ui.set_button_enabled(analyse_btn, True)):
            ui.set_button_enabled(analyse_btn, False)

    analyse_btn = ui.primary_button("Analyse performance", analyse, icon=ft.Icons.INSIGHTS, disabled=True)

    body = [
        ui.section_header(
            "Pre-recorded performance",
            "Upload a video and Voxure will analyse your posture frame by frame together with your voice.",
        ),
        ui.card(
            ft.Column(
                [
                    ui.label("Video"),
                    ft.Row(
                        [ui.outline_button("Choose video", pick, icon=ft.Icons.UPLOAD_FILE), ft.Container(file_label, expand=True)],
                        spacing=16,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    upload_bar,
                    ui.text("Supported: " + ", ".join(VIDEO_EXTENSIONS), size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT),
                ],
                spacing=12,
            ),
            padding=24,
        ),
        details_section,
        ft.Row([analyse_btn]),
        panel.control,
    ]
    return ui.scaffold("/coaching/upload", body, title="Pre-recorded analysis")
