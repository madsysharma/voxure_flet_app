"""
live_screen.py — "Live Recording Screen".

Replaces the old main_screen.py.  Fixes vs. that screen:
  * mediapipe ``mp.solutions`` no longer exists in current releases; pose and
    face landmarks come from pose_analysis (Tasks API, legacy fallback).
  * Camera frames were PNG-encoded into ``Image.src_base64`` (removed in Flet
    1.x) from a thread; they are now streamed with ``ft.RawImage`` from an
    asyncio task, while capture and inference run in worker threads.
  * The camera kept running after leaving the screen, switching cameras raced
    two capture threads, and toggling "detect pose/face" after starting the
    camera had no effect.  All three are fixed.
  * Cameras were probed synchronously (≈10 s on Windows) every time the screen
    was built; probing now runs once in the background.
  * The placeholder image came from via.placeholder.com, which no longer exists.
  * The screen can actually record a performance (video + microphone) and
    send it to the same analysis as uploaded videos, with live posture cues
    and a jaw-opening meter while you sing.
"""

from __future__ import annotations

import asyncio
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import flet as ft
import numpy as np

import knowledge_base as kb

from . import analysis_panel, data_manager, state, ui

PREVIEW_W, PREVIEW_H = 640, 480
_camera_cache: Dict[str, Any] = {"indices": None}


def _open_capture(index: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def list_cameras(max_index: int = 5) -> List[int]:
    if _camera_cache["indices"] is None:
        found = []
        log = getattr(getattr(cv2, "utils", None), "logging", None)
        previous = log.getLogLevel() if log else None
        if log:
            log.setLogLevel(log.LOG_LEVEL_SILENT)  # probing missing indices is noisy
        try:
            for i in range(max_index):
                cap = _open_capture(i)
                if cap.isOpened():
                    found.append(i)
                cap.release()
        finally:
            if log:
                log.setLogLevel(previous)
        _camera_cache["indices"] = found
    return list(_camera_cache["indices"])


class LiveSession:
    """Owns the camera, the landmark models and the optional recorder."""

    def __init__(self, page: ft.Page):
        self.page = page
        self.camera_index = 0
        self.running = False
        self.generation = 0  # bumped on every (re)start so stale loops exit
        self.future = None
        self.options = {"mirror": True, "pose": True, "face": False, "grayscale": False}
        self.pose = None
        self.face = None
        self.disabled: Dict[str, str] = {}
        self.smoother = None
        self.recorder = None
        self.cues: List[str] = []
        self.jaw: Optional[float] = None
        self.view: Optional[str] = None
        self.person = False

    # Runs in a worker thread -------------------------------------------------
    def _ensure_models(self) -> None:
        import pose_analysis

        if self.smoother is None:
            self.smoother = pose_analysis.PostureSmoother()
        for key, attr, factory in (
            ("pose", "pose", lambda: pose_analysis.PoseEstimator(video=True)),
            ("face", "face", lambda: pose_analysis.FaceEstimator(video=True)),
        ):
            if self.options[key] and getattr(self, attr) is None and key not in self.disabled:
                try:
                    setattr(self, attr, factory())
                except Exception as exc:
                    self.disabled[key] = str(exc)

    def process(self, frame: np.ndarray) -> np.ndarray:
        import pose_analysis

        self._ensure_models()
        recorder = self.recorder  # read once: the UI thread may clear it meanwhile
        if recorder is not None:
            recorder.write(frame)  # raw frame, no overlays
        display = frame.copy()
        if self.options["grayscale"]:
            display = cv2.cvtColor(cv2.cvtColor(display, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if self.options["pose"] and self.pose is not None:
            lm = self.pose.detect(frame)
            self.person = lm is not None
            assessment = None
            if lm is not None:
                norm = pose_analysis.to_classifier_input(lm)
                self.view = pose_analysis.camera_view(norm)
                assessment = pose_analysis.assess_posture(norm)
            self.cues = self.smoother.update(assessment)
            if lm is not None:
                pose_analysis.draw_pose(display, lm, flagged=bool(self.cues))
        if self.options["face"] and self.face is not None:
            face = self.face.detect(frame)
            self.jaw = pose_analysis.jaw_opening(face) if face is not None else None
            if face is not None:
                pose_analysis.draw_face(display, face)
        if self.options["mirror"]:
            display = cv2.flip(display, 1)
        h, w = display.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        display = cv2.resize(display, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

    def close_models(self) -> None:
        for attr in ("pose", "face"):
            obj = getattr(self, attr)
            if obj is not None:
                obj.close()
                setattr(self, attr, None)


def create_live_screen(page: ft.Page) -> ft.View:
    user = state.current_user(page)
    session = LiveSession(page)
    form = analysis_panel.DetailsForm(user)
    take: Dict[str, Optional[str]] = {"video": None, "audio": None}

    # ------------------------------------------------------------------ widgets
    raw = ft.RawImage(width=PREVIEW_W, height=PREVIEW_H, fit=ft.BoxFit.CONTAIN, visible=False)
    placeholder = ft.Container(
        content=ft.Column(
            [ft.Icon(ft.Icons.VIDEOCAM_OFF, size=48, color=ui.LAVENDER),
             ui.text("Camera is off", color=ui.WHITE),
             ui.text("Press “Start camera” to begin.", size=ui.SIZE_SMALL, color=ui.LIGHT_LAVENDER)],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=8,
        ),
        width=PREVIEW_W,
        height=PREVIEW_H,
        alignment=ft.Alignment.CENTER,
    )
    rec_badge = ft.Container(
        ft.Row([ft.Icon(ft.Icons.FIBER_MANUAL_RECORD, color=ui.WHITE, size=14),
                ui.text("REC 0:00", color=ui.WHITE, size=ui.SIZE_SMALL, weight=ft.FontWeight.W_600)], tight=True, spacing=6),
        bgcolor=ui.ERROR,
        padding=ft.Padding.symmetric(horizontal=10, vertical=4),
        left=12,
        top=12,
        visible=False,
    )
    rec_label: ft.Text = rec_badge.content.controls[1]
    preview = ft.Container(
        ft.Stack([placeholder, raw, rec_badge], width=PREVIEW_W, height=PREVIEW_H),
        bgcolor=ui.DARK_NAVY,
        width=PREVIEW_W,
        height=PREVIEW_H,
    )

    camera_dd = ui.dropdown("Camera", [("0", "Camera 0")], value="0", width=200)
    cue_list = ft.Column(spacing=8)
    view_text = ui.text("", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT)
    jaw_bar = ft.ProgressBar(value=0, color=ui.LAVENDER, bgcolor=ui.LIGHT_LAVENDER, bar_height=8, border_radius=0)
    jaw_row = ft.Column([ui.label("Jaw opening"), jaw_bar], spacing=6, visible=False)
    status = ui.text("", size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT)
    details_section = ft.Column(
        [ui.subheading("About this take"), form.control], spacing=14, visible=False,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
    )

    def set_cues() -> None:
        if not session.running:
            cue_list.controls = [ui.text("Start the camera to get live posture cues.", color=ui.TEXT_LIGHT, size=ui.SIZE_SMALL)]
        elif "pose" in session.disabled:
            cue_list.controls = [ui.text("Posture tracking unavailable: " + session.disabled["pose"], color=ui.ERROR, size=ui.SIZE_SMALL)]
        elif not session.options["pose"]:
            cue_list.controls = [ui.text("Turn on the posture overlay for live cues.", color=ui.TEXT_LIGHT, size=ui.SIZE_SMALL)]
        elif not session.person:
            cue_list.controls = [ui.text("Step into the frame so your upper body is visible.", color=ui.TEXT_LIGHT, size=ui.SIZE_SMALL)]
        elif not session.cues:
            cue_list.controls = [ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE, color=ui.SUCCESS, size=20),
                                         ui.text("Nicely aligned — keep it up!", size=ui.SIZE_SMALL + 1)])]
        else:
            cue_list.controls = [
                ft.Row([ft.Icon(ft.Icons.WARNING_AMBER, color=ui.WARNING, size=20),
                        ft.Column([ui.text(kb.POSTURE_LABELS[c], weight=ft.FontWeight.W_500, size=ui.SIZE_SMALL + 1),
                                   ui.text(kb.POSTURE_CUES[c], size=ui.SIZE_SMALL, color=ui.TEXT_LIGHT)],
                                  spacing=2, expand=True)],
                       vertical_alignment=ft.CrossAxisAlignment.START)
                for c in session.cues[:3]
            ]
        view_text.value = (
            f"Camera view: {session.view}. "
            + ("Turn side-on to also check head, back and pelvis." if session.view == "front" else "Face the camera to check shoulders and head tilt.")
            if session.running and session.person and session.view else ""
        )
        jaw_row.visible = session.running and session.options["face"] and "face" not in session.disabled
        jaw_bar.value = min(1.0, (session.jaw or 0) / 0.25)
        if "face" in session.disabled and session.options["face"]:
            status.value = "Face tracking unavailable: " + session.disabled["face"]
        ui.safe_update(cue_list, view_text, jaw_row, status)

    # --------------------------------------------------------------- camera loop
    async def camera_loop(previous, generation: int) -> None:
        def current() -> bool:
            return session.running and session.generation == generation

        if previous is not None:  # wait for the old loop to release the camera
            try:
                await asyncio.wrap_future(previous)
            except Exception:
                pass
        if not current():
            return
        cap = await asyncio.to_thread(_open_capture, session.camera_index)
        if not cap.isOpened():
            cap.release()
            session.running = False
            status.value = f"Could not open camera {session.camera_index}. Is another app using it?"
            ui.safe_update(status)
            update_buttons()
            return
        raw.visible, placeholder.visible = True, False
        status.value = ""
        ui.safe_update(preview, status)
        await asyncio.sleep(0.2)
        last_ui = 0.0
        try:
            while current():
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok:
                    status.value = "The camera stopped sending frames."
                    ui.safe_update(status)
                    break
                rgb = await asyncio.to_thread(session.process, frame)
                await raw.render(rgb, premultiplied=True)
                now = time.monotonic()
                if now - last_ui > 0.4:
                    last_ui = now
                    set_cues()
                    if session.recorder is not None:
                        m, s = divmod(int(session.recorder.elapsed), 60)
                        rec_label.value = f"REC {m}:{s:02d}"
                        ui.safe_update(rec_label)
        except Exception as exc:  # client gone, camera unplugged, render timeout…
            print(f"[live] camera loop ended: {exc!r}")
        finally:
            await asyncio.to_thread(cap.release)
            if session.generation == generation:  # not replaced by a newer loop
                await asyncio.to_thread(session.close_models)
                session.running = False
                raw.visible, placeholder.visible = False, True
                ui.safe_update(preview)
                set_cues()
                update_buttons()

    def start_camera(_=None) -> None:
        if session.running:
            return
        session.running = True
        session.generation += 1
        session.future = page.run_task(camera_loop, session.future, session.generation)
        update_buttons()

    def stop_camera(_=None) -> None:
        if session.recorder is not None:
            stop_recording()
        session.running = False
        update_buttons()

    def on_camera_change(e: ft.Event) -> None:
        session.camera_index = int(camera_dd.value or 0)
        if session.running and session.recorder is None:
            session.generation += 1  # the old loop exits; the new one waits for it
            session.future = page.run_task(camera_loop, session.future, session.generation)

    camera_dd.on_select = on_camera_change

    # ----------------------------------------------------------------- recording
    def start_recording(_=None) -> None:
        from recording import PerformanceRecorder

        out_dir = f"{data_manager.sessions_dir(user['id'])}/{time.strftime('%Y%m%d-%H%M%S')}"
        session.recorder = PerformanceRecorder(out_dir)
        session.recorder.start()
        if session.recorder.audio_error:
            ui.show_message(page, session.recorder.audio_error + " Only posture will be analysed.", error=True)
        take["video"] = take["audio"] = None
        details_section.visible = False
        rec_badge.visible = True
        if not session.running:
            start_camera()
        ui.safe_update(rec_badge, details_section)
        update_buttons()

    def stop_recording(_=None) -> None:
        rec = session.recorder
        session.recorder = None
        if rec is None:
            return
        video, audio = rec.stop()
        rec_badge.visible = False
        ui.safe_update(rec_badge)
        if not video or rec.elapsed < 3:
            ui.show_message(page, "That take was too short to analyse. Sing for at least a few seconds.", error=True)
            update_buttons()
            return
        take["video"], take["audio"] = video, audio
        details_section.visible = True
        ui.safe_update(details_section)
        update_buttons()
        ui.show_message(page, "Take recorded. Add some details and press “Analyse this take”.")

    def analyse(_=None) -> None:
        if not take["video"]:
            return
        if session.running:
            stop_camera()  # free the CPU for the analysis
        if panel.run(take["video"], form.values(), source="live", audio_path=take["audio"],
                     on_finished=lambda ok: update_buttons()):
            update_buttons()

    def reset() -> None:
        take["video"] = take["audio"] = None
        details_section.visible = False
        panel.results.visible = False
        ui.safe_update(details_section, panel.control)
        update_buttons()

    panel = analysis_panel.AnalysisPanel(page, user, on_reset=reset)

    # ------------------------------------------------------------------ toggles
    def toggle(key: str):
        def handler(e: ft.Event) -> None:
            session.options[key] = bool(e.control.value)
            if not session.options[key]:
                if key == "face":
                    session.jaw = None
                if key == "pose":
                    session.cues = []
            set_cues()
        return handler

    toggles = ft.Column(
        [
            ft.Switch(label=label, value=session.options[key], on_change=toggle(key), active_color=ui.NAVY,
                      label_text_style=ui.text_style(ui.SIZE_SMALL + 1))
            for key, label in (("pose", "Posture overlay & cues"), ("face", "Face & jaw tracking"),
                               ("mirror", "Mirror preview"), ("grayscale", "Grayscale"))
        ],
        spacing=4,
    )

    btn_camera = ui.outline_button("Start camera", start_camera, icon=ft.Icons.VIDEOCAM)
    btn_record = ui.primary_button("Record take", start_recording, icon=ft.Icons.FIBER_MANUAL_RECORD)
    btn_analyse = ui.primary_button("Analyse this take", analyse, icon=ft.Icons.INSIGHTS, disabled=True)

    def update_buttons() -> None:
        recording = session.recorder is not None
        btn_camera.content = "Stop camera" if session.running else "Start camera"
        btn_camera.icon = ft.Icons.VIDEOCAM_OFF if session.running else ft.Icons.VIDEOCAM
        btn_camera.on_click = stop_camera if session.running else start_camera
        btn_camera.disabled = recording or panel.running
        label: ft.Text = btn_record.content.controls[-1]
        icon: ft.Icon = btn_record.content.controls[0]
        label.value = "Stop recording" if recording else "Record take"
        icon.icon = ft.Icons.STOP if recording else ft.Icons.FIBER_MANUAL_RECORD
        btn_record.on_click = stop_recording if recording else start_recording
        ui.set_button_enabled(btn_record, not panel.running)
        ui.set_button_enabled(btn_analyse, bool(take["video"]) and not recording and not panel.running)
        camera_dd.disabled = recording
        ui.safe_update(btn_camera, btn_record, camera_dd)

    # ------------------------------------------------------------- lifecycle
    async def probe_cameras() -> None:
        indices = await asyncio.to_thread(list_cameras)
        if not indices:
            status.value = "No camera was found. You can still upload a pre-recorded video."
            ui.safe_update(status)
            return
        camera_dd.options = [ft.DropdownOption(key=str(i), text=f"Camera {i}") for i in indices]
        if session.camera_index not in indices:
            session.camera_index = indices[0]
        camera_dd.value = str(session.camera_index)
        ui.safe_update(camera_dd)

    def cleanup() -> None:
        if session.recorder is not None:
            session.recorder.stop()
            session.recorder = None
        session.running = False

    state.register_cleanup(page, "live", cleanup)
    page.run_task(probe_cameras)
    set_cues()

    body = [
        ui.section_header("Live recording", "Sing in front of your camera. Voxure coaches your posture as you go."),
        ft.ResponsiveRow(
            [
                ft.Column(
                    [
                        preview,
                        ft.Row([camera_dd, btn_camera, btn_record], wrap=True, spacing=12,
                               vertical_alignment=ft.CrossAxisAlignment.CENTER),
                        status,
                    ],
                    spacing=12,
                    col={"xs": 12, "lg": 7},
                ),
                ft.Column(
                    [
                        ui.card(
                            ft.Column([ui.label("Live posture cues"), cue_list, view_text, jaw_row], spacing=12),
                            padding=24,
                        ),
                        ui.card(ft.Column([ui.label("Preview options"), toggles], spacing=8), padding=24),
                    ],
                    spacing=16,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    col={"xs": 12, "lg": 5},
                ),
            ],
            spacing=24,
            run_spacing=24,
        ),
        details_section,
        ft.Row([btn_analyse]),
        panel.control,
    ]
    return ui.scaffold("/coaching/live", body, title="Live recording")
