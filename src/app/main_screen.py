import flet as ft
from . import ui
import threading
import cv2
import base64
import io
from PIL import Image
from typing import List, Dict, Any, Tuple
import mediapipe as mp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_available_cameras() -> List[int]:
    cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append(i)
        cap.release()
    return cameras


def process_frame(
    frame,
    processing_options: Dict[str, bool],
    # FIX: accept pre-created mediapipe objects to avoid per-frame re-init
    face_mesh_instance=None,
    pose_instance=None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Process a video frame.  MediaPipe objects are now passed in so they are
    created once outside the loop, preventing resource leaks and the severe
    per-frame overhead of re-initialising them.
    """
    metadata: Dict[str, Any] = {}

    if processing_options.get("grayscale"):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

    if processing_options.get("flip"):
        frame = cv2.flip(frame, 1)

    if processing_options.get("detect_face") and face_mesh_instance is not None:
        results = face_mesh_instance.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        if results.multi_face_landmarks:
            metadata["face_detected"] = True
            for face_lm in results.multi_face_landmarks:
                mp.solutions.drawing_utils.draw_landmarks(
                    image=frame,
                    landmark_list=face_lm,
                    connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=(
                        mp.solutions.drawing_styles
                        .get_default_face_mesh_tesselation_style()
                    ),
                )
        else:
            metadata["face_detected"] = False

    if processing_options.get("detect_pose") and pose_instance is not None:
        results = pose_instance.process(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )
        if results.pose_landmarks:
            metadata["pose_detected"] = True
            mp.solutions.drawing_utils.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp.solutions.pose.POSE_CONNECTIONS,
            )
        else:
            metadata["pose_detected"] = False

    return frame, metadata


# ---------------------------------------------------------------------------
# Screen factory
# ---------------------------------------------------------------------------

def create_main_screen(page: ft.Page) -> ft.Column:
    video_image = ft.Image(
        src="https://via.placeholder.com/600x400?text=No+Video",
        width=600,
        height=400,
        fit=ft.ImageFit.CONTAIN,
        gapless_playback=True,
    )

    feedback_text_area = ft.Text(
        "Posture analysis, vocal feedback, and personalised suggestions will appear here…",
        size=ui.SIZE_CAPTION,
        font_family=ui.FONT_ITALIC,
        color=ui.TEXT_LIGHT,
    )

    # ---------------------------------------------------------------- state
    camera_active_ref = [False]
    stop_camera_event = threading.Event()

    # FIX: use a list cell so nested functions can reassign via index
    selected_camera_index = [0]

    processing_options: Dict[str, bool] = {
        "grayscale": False,
        "flip": False,
        "detect_face": False,
        "detect_pose": False,
    }

    available_cameras = get_available_cameras()
    if available_cameras and selected_camera_index[0] not in available_cameras:
        selected_camera_index[0] = available_cameras[0]

    # --------------------------------------------------------- dropdowns/checkboxes
    def on_camera_change(e):
        selected_camera_index[0] = int(e.control.value)
        if camera_active_ref[0]:
            stop_camera()
            start_camera()

    camera_dropdown = ft.Dropdown(
        label="Select Camera",
        options=[
            ft.dropdown.Option(str(i), f"Camera {i}") for i in available_cameras
        ],
        value=str(selected_camera_index[0]),
        width=200,
        on_change=on_camera_change,
        border_color=ui.NAVY,
        focused_border_color=ui.LAVENDER,
        text_style=ft.TextStyle(font_family=ui.FONT_BODY, size=ui.SIZE_BODY),
    )

    def on_processing_change(opt: str):
        def handler(e):
            processing_options[opt] = e.control.value
        return handler

    processing_controls = ft.Column(
        [
            ft.Text(
                "Processing Options",
                size=ui.SIZE_H3,
                weight=ft.FontWeight.BOLD,
                font_family=ui.FONT_SUBHEAD,
                color=ui.NAVY,
            ),
            ft.Checkbox(
                label="Grayscale",
                value=processing_options["grayscale"],
                on_change=on_processing_change("grayscale"),
                active_color=ui.NAVY,
            ),
            ft.Checkbox(
                label="Flip Horizontal",
                value=processing_options["flip"],
                on_change=on_processing_change("flip"),
                active_color=ui.NAVY,
            ),
            ft.Checkbox(
                label="Detect Face",
                value=processing_options["detect_face"],
                on_change=on_processing_change("detect_face"),
                active_color=ui.NAVY,
            ),
            ft.Checkbox(
                label="Detect Pose",
                value=processing_options["detect_pose"],
                on_change=on_processing_change("detect_pose"),
                active_color=ui.NAVY,
            ),
        ]
    )

    # ------------------------------------------------------- camera loop
    def update_video(frame):
        frame = cv2.resize(frame, (640, 480))
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        video_image.src_base64 = base64.b64encode(buf.getvalue()).decode()
        try:
            video_image.update()
        except Exception:
            pass

    def camera_loop():
        # FIX: create MediaPipe objects once per session, not per frame
        face_mesh = None
        pose_obj = None
        try:
            if processing_options.get("detect_face"):
                face_mesh = mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
            if processing_options.get("detect_pose"):
                pose_obj = mp.solutions.pose.Pose(
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )

            # FIX: read current camera index from the list cell
            cap = cv2.VideoCapture(selected_camera_index[0])
            if not cap.isOpened():
                raise RuntimeError(
                    f"Could not open camera {selected_camera_index[0]}"
                )

            while not stop_camera_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                processed, metadata = process_frame(
                    frame, processing_options, face_mesh, pose_obj
                )
                update_video(processed)

                parts = []
                if "face_detected" in metadata:
                    parts.append(f"Face detected: {metadata['face_detected']}")
                if "pose_detected" in metadata:
                    parts.append(f"Pose detected: {metadata['pose_detected']}")
                if parts:
                    feedback_text_area.value = "\n".join(parts)
                    try:
                        feedback_text_area.update()
                    except Exception:
                        pass
        except Exception as exc:
            print(f"Camera error: {exc}")
        finally:
            if face_mesh is not None:
                face_mesh.close()
            if pose_obj is not None:
                pose_obj.close()
            if "cap" in dir() and cap.isOpened():
                cap.release()

    def start_camera():
        if camera_active_ref[0]:
            return
        stop_camera_event.clear()
        threading.Thread(target=camera_loop, daemon=True).start()
        camera_active_ref[0] = True
        feedback_text_area.value = f"Camera {selected_camera_index[0]} started."
        try:
            feedback_text_area.update()
        except Exception:
            pass

    def stop_camera():
        if not camera_active_ref[0]:
            return
        stop_camera_event.set()
        camera_active_ref[0] = False
        feedback_text_area.value = "Camera stopped."
        video_image.src = "https://via.placeholder.com/600x400?text=No+Video"
        # FIX: must set src_base64 to None *and* reassign src so Flet
        # falls back to the placeholder URL instead of showing last frame
        video_image.src_base64 = None
        try:
            feedback_text_area.update()
            video_image.update()
        except Exception:
            pass

    # ---------------------------------------------------------------- buttons
    btn_style_navy = ft.ButtonStyle(
        color=ui.WHITE,
        bgcolor=ui.NAVY,
        shape=ft.RoundedRectangleBorder(radius=ui.BORDER_RADIUS),
        padding=15,
        text_style=ft.TextStyle(font_family=ui.FONT_SUBHEAD, size=ui.SIZE_BODY),
    )
    btn_style_peach = ft.ButtonStyle(
        color=ui.WHITE,
        bgcolor=ui.PEACH,
        shape=ft.RoundedRectangleBorder(radius=ui.BORDER_RADIUS),
        padding=15,
        text_style=ft.TextStyle(font_family=ui.FONT_SUBHEAD, size=ui.SIZE_BODY),
    )
    btn_style_lavender = ft.ButtonStyle(
        color=ui.WHITE,
        bgcolor=ui.LAVENDER,
        shape=ft.RoundedRectangleBorder(radius=ui.BORDER_RADIUS),
        padding=15,
        text_style=ft.TextStyle(font_family=ui.FONT_SUBHEAD, size=ui.SIZE_BODY),
    )

    btn_start_camera = ft.ElevatedButton(
        text="Start Camera",
        icon=ft.icons.VIDEO_CAMERA_FRONT,
        width=180,
        style=btn_style_navy,
        on_click=lambda e: start_camera(),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )
    btn_stop_camera = ft.ElevatedButton(
        text="Stop Camera",
        icon=ft.icons.STOP_CIRCLE_OUTLINED,
        width=180,
        style=btn_style_peach,
        on_click=lambda e: stop_camera(),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )

    # -------------------------------------------------- file picker / dialog
    def on_file_picked(e: ft.FilePickerResultEvent):
        if not e.files:
            return
        uploaded_video_path = e.files[0].path

        lyrics_field = ft.TextField(
            label="Lyrics",
            multiline=True,
            width=400,
            border_color=ui.NAVY,
            focused_border_color=ui.LAVENDER,
            text_style=ft.TextStyle(font_family=ui.FONT_BODY),
        )
        desc_field = ft.TextField(
            label="Performance Description",
            multiline=True,
            width=400,
            border_color=ui.NAVY,
            focused_border_color=ui.LAVENDER,
            text_style=ft.TextStyle(font_family=ui.FONT_BODY),
        )

        dialog = ft.AlertDialog(
            title=ft.Text(
                "Enter Performance Details",
                font_family=ui.FONT_HEADING,
                size=ui.SIZE_H3,
                color=ui.NAVY,
            ),
            content=ft.Column([lyrics_field, desc_field], tight=True),
            actions=[],
        )

        def on_submit_critique(ev):
            # FIX: corrected call signature — posture_description and
            # vocal_technique_description are passed as empty strings when not
            # yet available (they come from the model pipeline); user_profile
            # param that did not exist in the function has been removed.
            try:
                from ..vocal_coaching_rag import generate_rag_critique
                critique, _ = generate_rag_critique(
                    lyrics=lyrics_field.value or "",
                    performance_description=desc_field.value or "",
                    posture_description="",
                    vocal_technique_description="",
                    video_path=uploaded_video_path,
                )
                feedback_text_area.value = f"AI Critique:\n{critique}"
            except Exception as exc:
                feedback_text_area.value = f"Critique generation failed:\n{exc}"
            # FIX: use page.close() — page.dialog is deprecated in Flet 0.24+
            page.close(dialog)
            feedback_text_area.update()

        dialog.actions = [
            ft.TextButton(
                "Submit",
                on_click=on_submit_critique,
                style=ft.ButtonStyle(
                    color=ui.NAVY,
                    text_style=ft.TextStyle(font_family=ui.FONT_SUBHEAD),
                ),
            ),
            ft.TextButton(
                "Cancel",
                # FIX: close via page.close()
                on_click=lambda ev: page.close(dialog),
                style=ft.ButtonStyle(
                    color=ui.TEXT_LIGHT,
                    text_style=ft.TextStyle(font_family=ui.FONT_BODY),
                ),
            ),
        ]
        # FIX: use page.open() — page.dialog = ... is deprecated in Flet 0.24+
        page.open(dialog)

    # FIX: only add FilePicker to overlay if it hasn't been added already
    # (prevents duplicates when the user navigates away and returns)
    existing_pickers = [c for c in page.overlay if isinstance(c, ft.FilePicker)]
    if existing_pickers:
        file_picker = existing_pickers[0]
        file_picker.on_result = on_file_picked
    else:
        file_picker = ft.FilePicker(on_result=on_file_picked)
        page.overlay.append(file_picker)

    btn_upload_video = ft.ElevatedButton(
        text="Upload Video",
        icon=ft.icons.UPLOAD_FILE_OUTLINED,
        width=250,
        on_click=lambda _: file_picker.pick_files(
            allow_multiple=False,
            allowed_extensions=["mp4", "mov", "avi", "mkv", "webm"],
        ),
        style=btn_style_lavender,
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )
    btn_journal = ft.ElevatedButton(
        text="Vocal Journal",
        icon=ft.icons.BOOK,
        width=250,
        on_click=lambda _: page.go("/journal"),
        style=btn_style_peach,
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )

    action_buttons = ft.ResponsiveRow(
        controls=[
            ft.Container(btn_start_camera,  col={"xs": 12, "sm": 6, "md": 3}),
            ft.Container(btn_stop_camera,   col={"xs": 12, "sm": 6, "md": 3}),
            ft.Container(btn_upload_video,  col={"xs": 12, "sm": 6, "md": 3}),
            ft.Container(btn_journal,       col={"xs": 12, "sm": 6, "md": 3}),
        ],
        alignment=ft.MainAxisAlignment.CENTER,
        run_spacing=10,
        spacing=10,
    )

    feedback_container = ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    "Real-time Feedback & Coaching",
                    size=ui.SIZE_H2,
                    weight=ft.FontWeight.BOLD,
                    font_family=ui.FONT_HEADING,
                    color=ui.NAVY,
                ),
                ft.Divider(color=ui.LAVENDER),
                feedback_text_area,
            ],
            scroll=ft.ScrollMode.AUTO,
            spacing=10,
        ),
        expand=True,
        bgcolor=ft.colors.with_opacity(0.05, ui.LAVENDER),
        border=ft.border.all(1, ft.colors.with_opacity(0.3, ui.LAVENDER)),
        border_radius=ui.BORDER_RADIUS,
        padding=15,
        margin=ft.margin.only(top=20),
        shadow=ui.CARD_SHADOW,
    )

    return ft.Column(
        controls=[
            ui.create_app_header(),
            ft.Divider(color=ui.LAVENDER),
            video_image,
            camera_dropdown,
            processing_controls,
            action_buttons,
            feedback_container,
        ],
        alignment=ft.MainAxisAlignment.START,
        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        spacing=15,
        expand=True,
        scroll=ft.ScrollMode.AUTO,
    )
