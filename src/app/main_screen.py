import flet as ft
from . import ui
import threading
import cv2
import base64
import io
from PIL import Image
from typing import List, Dict, Any, Tuple
import mediapipe as mp

def get_available_cameras() -> List[int]:
    """Get list of available camera indices (robust)"""
    cameras = []
    for i in range(10):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            cameras.append(i)
        cap.release()
    return cameras

def process_frame(frame, processing_options: Dict[str, bool] = None) -> Tuple[Any, Dict[str, Any]]:
    """
    Process video frame with various options
    Returns processed frame and metadata
    """
    if processing_options is None:
        processing_options = {
            'grayscale': False,
            'flip': False,
            'detect_face': False,
            'detect_pose': False
        }

    metadata = {}

    # Basic processing
    if processing_options.get('grayscale'):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)

    if processing_options.get('flip'):
        frame = cv2.flip(frame, 1)

    # Advanced processing with MediaPipe
    if processing_options.get('detect_face') or processing_options.get('detect_pose'):
        if processing_options.get('detect_face'):
            face_mesh = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_face_landmarks:
                metadata['face_detected'] = True
                for face_landmarks in results.multi_face_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
                    )
            else:
                metadata['face_detected'] = False

        if processing_options.get('detect_pose'):
            pose = mp.solutions.pose.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                metadata['pose_detected'] = True
                mp.solutions.drawing_utils.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp.solutions.pose.POSE_CONNECTIONS
                )
            else:
                metadata['pose_detected'] = False

    return frame, metadata

def create_main_screen(page: ft.Page):
    video_image = ft.Image(
        src="https://via.placeholder.com/600x400?text=No+Video",
        width=600,
        height=400,
        fit=ft.ImageFit.CONTAIN,
        gapless_playback=True,
    )

    feedback_text_area = ft.Text(
        "Posture analysis, vocal feedback, and personalized suggestions will appear here...",
        size=14,
        italic=True,
        color=ui.TEXT_LIGHT,
    )

    camera_active_ref = [False]
    camera_thread_ref = [None]
    stop_camera_event = threading.Event()
    selected_camera_index = 0
    processing_options = {
        'grayscale': False,
        'flip': False,
        'detect_face': False,
        'detect_pose': False,
    }

    def on_camera_change(e):
        nonlocal selected_camera_index
        selected_camera_index = int(e.control.value)
        stop_camera()
        start_camera()

    available_cameras = get_available_cameras()
    if selected_camera_index not in available_cameras and available_cameras:
        selected_camera_index = available_cameras[0]

    camera_dropdown = ft.Dropdown(
        label="Select Camera",
        options=[ft.dropdown.Option(str(i), f"Camera {i}") for i in available_cameras],
        value=str(selected_camera_index),
        width=200,
        on_change=on_camera_change,
        border_color=ui.NAVY,
        focused_border_color=ui.LAVENDER,
    )

    def on_processing_change(opt):
        def handler(e):
            processing_options[opt] = e.control.value
        return handler

    processing_controls = ft.Column([
        ft.Text("Processing Options", size=16, weight=ft.FontWeight.BOLD),
        ft.Checkbox(label="Grayscale", value=processing_options['grayscale'], on_change=on_processing_change('grayscale')),
        ft.Checkbox(label="Flip Horizontal", value=processing_options['flip'], on_change=on_processing_change('flip')),
        ft.Checkbox(label="Detect Face", value=processing_options['detect_face'], on_change=on_processing_change('detect_face')),
        ft.Checkbox(label="Detect Pose", value=processing_options['detect_pose'], on_change=on_processing_change('detect_pose')),
    ])

    def update_video_image_from_frame(frame):
        frame = cv2.resize(frame, (640, 480))
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img)
        buf = io.BytesIO()
        pil_img.save(buf, format='PNG')
        data = buf.getvalue()
        b64str = base64.b64encode(data).decode()
        video_image.src_base64 = b64str
        video_image.update()

    def camera_loop():
        try:
            cap = cv2.VideoCapture(selected_camera_index)
            if not cap.isOpened():
                raise Exception(f"Could not open camera {selected_camera_index}")

            while not stop_camera_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                processed_frame, metadata = process_frame(frame, processing_options)
                update_video_image_from_frame(processed_frame)

                feedback_parts = []
                if 'face_detected' in metadata:
                    feedback_parts.append(f"Face detected: {metadata['face_detected']}")
                if 'pose_detected' in metadata:
                    feedback_parts.append(f"Pose detected: {metadata['pose_detected']}")

                if feedback_parts:
                    feedback_text_area.value = "\n".join(feedback_parts)
                    feedback_text_area.update()

            cap.release()
        except Exception as e:
            print(f"Camera error: {e}")

    def start_camera():
        if camera_active_ref[0]:
            return
        stop_camera_event.clear()
        thread = threading.Thread(target=camera_loop, daemon=True)
        thread.start()
        camera_thread_ref[0] = thread
        camera_active_ref[0] = True
        feedback_text_area.value = f"Camera {selected_camera_index} started."
        feedback_text_area.update()

    def stop_camera():
        if camera_active_ref[0]:
            stop_camera_event.set()
            camera_active_ref[0] = False
            feedback_text_area.value = "Camera stopped."
            feedback_text_area.update()
            video_image.src = "https://via.placeholder.com/600x400?text=No+Video"
            video_image.src_base64 = None
            video_image.update()

    btn_start_camera = ft.ElevatedButton(
        text="Start Camera",
        icon=ft.icons.VIDEO_CAMERA_FRONT,
        width=180,
        style=ft.ButtonStyle(
            color=ui.WHITE,
            bgcolor=ui.NAVY,
            shape=ft.RoundedRectangleBorder(radius=8),
            padding=15,
        ),
        on_click=lambda e: start_camera(),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )

    btn_stop_camera = ft.ElevatedButton(
        text="Stop Camera",
        icon=ft.icons.STOP_CIRCLE_OUTLINED,
        width=180,
        style=ft.ButtonStyle(
            color=ui.WHITE,
            bgcolor=ui.PEACH,
            shape=ft.RoundedRectangleBorder(radius=8),
            padding=15,
        ),
        on_click=lambda e: stop_camera(),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic"),
    )

    action_buttons = ft.ResponsiveRow(
        controls=[
            ft.Container(btn_start_camera, col={"xs": 12, "sm": 6, "md": 3}),
            ft.Container(btn_stop_camera, col={"xs": 12, "sm": 6, "md": 3}),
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
                    size=20,
                    weight=ft.FontWeight.BOLD,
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
        border_radius=10,
        padding=15,
        margin=ft.margin.only(top=20),
        shadow=ft.BoxShadow(
            spread_radius=1,
            blur_radius=10,
            color=ft.colors.with_opacity(0.2, ui.DARK_NAVY),
            offset=ft.Offset(2, 2),
        ),
    )

    def on_file_picked(e: ft.FilePickerResultEvent):
        if e.files:
            selected_file = e.files[0]
            uploaded_video_path = selected_file.path

            lyrics_field = ft.TextField(label="Lyrics", multiline=True, width=400)
            desc_field = ft.TextField(label="Performance Description", multiline=True, width=400)

            def on_submit_critique(ev):
                lyrics = lyrics_field.value
                performance_description = desc_field.value
                from ..vocal_coaching_rag import generate_rag_critique

                critique, entry = generate_rag_critique(
                    video_path=uploaded_video_path,
                    lyrics=lyrics,
                    performance_description=performance_description,
                    user_profile={"name": "test_user"}
                )
                feedback_text_area.value = f"AI Critique:\n{critique}"
                feedback_text_area.update()
                page.dialog.open = False
                page.update()

            dialog = ft.AlertDialog(
                title=ft.Text("Enter Performance Details"),
                content=ft.Column([lyrics_field, desc_field]),
                actions=[ft.TextButton("Submit", on_click=on_submit_critique)],
            )
            page.dialog = dialog
            dialog.open = True
            page.update()

    file_picker = ft.FilePicker(on_result=on_file_picked)
    page.overlay.append(file_picker)

    btn_upload_video = ft.ElevatedButton(
        text="Upload Video",
        icon=ft.icons.UPLOAD_FILE_OUTLINED,
        width=250,
        on_click=lambda _: file_picker.pick_files(
            allow_multiple=False,
            allowed_extensions=["mp4", "mov", "avi", "mkv", "webm"]
        ),
        style=ft.ButtonStyle(
            color=ui.WHITE,
            bgcolor=ui.LAVENDER,
            shape=ft.RoundedRectangleBorder(radius=8),
            padding=15
        ),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic")
    )

    action_buttons.controls.append(
        ft.Container(btn_upload_video, col={"xs": 12, "sm": 6, "md": 3})
    )

    btn_journal = ft.ElevatedButton(
        text="Vocal Journal",
        icon=ft.icons.BOOK,
        width=250,
        on_click=lambda _: page.go("/journal"),
        style=ft.ButtonStyle(
            color=ui.WHITE,
            bgcolor=ui.PEACH,
            shape=ft.RoundedRectangleBorder(radius=8),
            padding=15
        ),
        on_hover=ui.on_hover_animation,
        scale=ft.Scale(1),
        animate_scale=ft.Animation(300, "easeOutCubic")
    )

    action_buttons.controls.append(
        ft.Container(btn_journal, col={"xs": 12, "sm": 6, "md": 3})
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
    )
