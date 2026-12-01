"""
pose_analysis.py — BlazePose landmarks, posture rules and face/jaw tracking.

Why this module exists
----------------------
* mediapipe ≥ 0.10.30 removed the legacy ``mp.solutions`` API that the live
  screen used, so face/pose detection crashed on a fresh install.  This module
  uses the MediaPipe **Tasks** API (PoseLandmarker / FaceLandmarker — the
  BlazePose GHUM landmark model) and falls back to ``mp.solutions`` when an
  older mediapipe is installed.  Task model files are downloaded once into
  the app-data ``models`` folder (or point ``VOXURE_POSE_MODEL`` /
  ``VOXURE_FACE_MODEL`` at local copies).
* ``blazepose_mpii.pth`` is the BlazePose *detector* (anchor boxes), not the
  33-point landmark model, so its output could never be fed to the posture
  classifier.  Landmarks now come from PoseLandmarker.
* The posture rules in models.py were mis-specified: ``bent_knees`` fired for
  every upright pose (knees are always above ankles), ``flat_back`` could only
  fire with a horizontal torso, ``raised_chest`` actually measured shoulder
  asymmetry, and the side-view rules were applied to front-facing videos.
  The rules below use joint angles, ear-over-shoulder alignment and visibility,
  and they report which issues can be judged from the current camera angle.

Everything here is torch-free so the UI can import it cheaply.
"""

from __future__ import annotations

import math
import os
import threading
import urllib.request
from collections import Counter, deque
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from knowledge_base import POSTURE_ISSUES

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - reported to the user at runtime
    mp = None

# ---------------------------------------------------------------------------
# Landmark indices (BlazePose 33-point topology)
# ---------------------------------------------------------------------------
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_HIP, R_HIP = 11, 12, 23, 24
L_KNEE, R_KNEE, L_ANK, R_ANK = 25, 26, 27, 28

POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

# Face landmarks (FaceMesh / FaceLandmarker topology)
FACE_TOP, FACE_CHIN, LIP_UPPER, LIP_LOWER = 10, 152, 13, 14
LIPS_OUTLINE = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

MODEL_URLS = {
    "pose_lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "pose_full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "face": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}
_ENV_OVERRIDES = {"pose_lite": "VOXURE_POSE_MODEL", "pose_full": "VOXURE_POSE_MODEL", "face": "VOXURE_FACE_MODEL"}
_download_lock = threading.Lock()


class VisionUnavailable(RuntimeError):
    """Raised when no MediaPipe backend can be initialised."""


def _models_dir() -> str:
    path = os.environ.get("VOXURE_MODELS_DIR")
    if not path:
        try:
            from app import data_manager

            path = data_manager.models_dir()
        except Exception:
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "storage", "data", "models")
    os.makedirs(path, exist_ok=True)
    return path


def ensure_model(name: str) -> str:
    """Return a local path to a MediaPipe .task model, downloading it once."""
    override = os.environ.get(_ENV_OVERRIDES[name])
    if override and os.path.exists(override):
        return override
    url = MODEL_URLS[name]
    path = os.path.join(_models_dir(), os.path.basename(url))
    with _download_lock:
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            tmp = path + ".part"
            try:
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, path)
            except Exception as exc:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise VisionUnavailable(
                    f"Could not download the MediaPipe model ({os.path.basename(url)}). "
                    f"Connect to the internet once, or set {_ENV_OVERRIDES[name]} to a local file. ({exc})"
                ) from exc
    return path


def _has_tasks() -> bool:
    try:
        from mediapipe.tasks.python import vision  # noqa: F401
        return True
    except Exception:
        return False


def _has_legacy() -> bool:
    return mp is not None and hasattr(mp, "solutions")


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
class PoseEstimator:
    """
    33-point BlazePose landmarks for a BGR frame.

    ``detect`` returns an array of shape (33, 4): x and y in pixels, z (relative
    depth) and visibility in [0, 1]; or None when nobody is found.
    ``video=True`` enables temporal tracking (frames must arrive in order).
    """

    def __init__(self, video: bool = True, accurate: bool = False):
        if mp is None:
            raise VisionUnavailable("mediapipe is not installed (pip install mediapipe).")
        self._video = video
        self._ts = 0
        self._legacy = None
        self._task = None
        if _has_legacy():
            self._legacy = mp.solutions.pose.Pose(
                static_image_mode=not video,
                model_complexity=2 if accurate else 1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        elif _has_tasks():
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            options = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_path=ensure_model("pose_full" if accurate else "pose_lite")
                ),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_poses=1,
            )
            self._task = vision.PoseLandmarker.create_from_options(options)
        else:
            raise VisionUnavailable("This mediapipe build has neither the Tasks nor the legacy API.")

    def detect(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._legacy is not None:
            res = self._legacy.process(rgb)
            if not res.pose_landmarks:
                return None
            pts = res.pose_landmarks.landmark
            return np.array([[p.x * w, p.y * h, p.z, p.visibility] for p in pts], dtype=np.float32)

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        if self._video:
            self._ts += 33  # timestamps must increase monotonically
            res = self._task.detect_for_video(image, self._ts)
        else:
            res = self._task.detect(image)
        if not res.pose_landmarks:
            return None
        pts = res.pose_landmarks[0]
        return np.array(
            [[p.x * w, p.y * h, p.z, p.visibility if p.visibility is not None else 1.0] for p in pts],
            dtype=np.float32,
        )

    def close(self) -> None:
        for obj in (self._legacy, self._task):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._legacy = self._task = None


class FaceEstimator:
    """Face landmarks (pixels) for a BGR frame, or None."""

    def __init__(self, video: bool = True):
        if mp is None:
            raise VisionUnavailable("mediapipe is not installed (pip install mediapipe).")
        self._video = video
        self._ts = 0
        self._legacy = None
        self._task = None
        if _has_legacy():
            self._legacy = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=not video,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        elif _has_tasks():
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            options = vision.FaceLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=ensure_model("face")),
                running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
                num_faces=1,
            )
            self._task = vision.FaceLandmarker.create_from_options(options)
        else:
            raise VisionUnavailable("This mediapipe build has neither the Tasks nor the legacy API.")

    def detect(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._legacy is not None:
            res = self._legacy.process(rgb)
            if not res.multi_face_landmarks:
                return None
            pts = res.multi_face_landmarks[0].landmark
        else:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            if self._video:
                self._ts += 33
                res = self._task.detect_for_video(image, self._ts)
            else:
                res = self._task.detect(image)
            if not res.face_landmarks:
                return None
            pts = res.face_landmarks[0]
        return np.array([[p.x * w, p.y * h] for p in pts], dtype=np.float32)

    def close(self) -> None:
        for obj in (self._legacy, self._task):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        self._legacy = self._task = None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
_LAVENDER_BGR = (217, 156, 177)
_PEACH_BGR = (163, 182, 255)
_NAVY_BGR = (95, 58, 30)


def draw_pose(frame: np.ndarray, lm: np.ndarray, flagged: bool = False) -> None:
    color = _PEACH_BGR if flagged else _LAVENDER_BGR
    for a, b in POSE_CONNECTIONS:
        if lm[a, 3] > 0.5 and lm[b, 3] > 0.5:
            cv2.line(frame, (int(lm[a, 0]), int(lm[a, 1])), (int(lm[b, 0]), int(lm[b, 1])), color, 3, cv2.LINE_AA)
    for x, y, _, v in lm:
        if v > 0.5:
            cv2.circle(frame, (int(x), int(y)), 4, _NAVY_BGR, -1, cv2.LINE_AA)


def draw_face(frame: np.ndarray, face: np.ndarray) -> None:
    for ring in (FACE_OVAL, LIPS_OUTLINE):
        pts = face[ring].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], True, _LAVENDER_BGR, 1, cv2.LINE_AA)


def jaw_opening(face: np.ndarray) -> float:
    """Lip gap as a fraction of face height (≈0 closed, ≈0.15+ wide open)."""
    face_h = np.linalg.norm(face[FACE_TOP] - face[FACE_CHIN]) + 1e-6
    return float(np.linalg.norm(face[LIP_UPPER] - face[LIP_LOWER]) / face_h)


# ---------------------------------------------------------------------------
# Normalisation (same convention as models.normalize_pose_keypoints)
# ---------------------------------------------------------------------------
def normalize_pose_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Centre on the mid-hip and scale so the hip→shoulder distance is 1."""
    hip_center = (keypoints[L_HIP, :2] + keypoints[R_HIP, :2]) / 2
    shoulder_center = (keypoints[L_SH, :2] + keypoints[R_SH, :2]) / 2
    scale = 1.0 / (np.linalg.norm(shoulder_center - hip_center) + 1e-6)
    out = keypoints.copy()
    out[:, 0] = (keypoints[:, 0] - hip_center[0]) * scale
    out[:, 1] = (keypoints[:, 1] - hip_center[1]) * scale
    return out


def to_classifier_input(lm: np.ndarray) -> np.ndarray:
    """(33, 4) pixel landmarks → (33, 3) [x, y, visibility] normalised for PostureMLP."""
    pose = np.stack([lm[:, 0], lm[:, 1], lm[:, 3]], axis=1).astype(np.float32)
    return normalize_pose_keypoints(pose)


# ---------------------------------------------------------------------------
# Posture rules
# ---------------------------------------------------------------------------
def _visible(pose: np.ndarray, *idx: int, thr: float = 0.5) -> bool:
    if pose.shape[1] < 3:
        return True
    return bool(np.all(pose[list(idx), 2] >= thr))


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC in degrees."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def camera_view(pose: np.ndarray) -> str:
    """'side' when the shoulders overlap in the image, else 'front'."""
    width = abs(pose[L_SH, 0] - pose[R_SH, 0])
    return "side" if width < 0.35 else "front"


def assess_posture(pose: np.ndarray) -> Dict[str, Optional[bool]]:
    """
    Judge each posture issue on one normalised pose (33 × ≥2, image y down,
    hip centre at the origin, torso length 1).

    Returns issue → True / False, or None when it cannot be judged from this
    frame (joints not visible, or the issue needs a side view).
    """
    p = pose[:, :2]
    side = camera_view(pose) == "side"
    ear = (p[L_EAR] + p[R_EAR]) / 2
    sh = (p[L_SH] + p[R_SH]) / 2
    hip = (p[L_HIP] + p[R_HIP]) / 2
    knee = (p[L_KNEE] + p[R_KNEE]) / 2
    ank = (p[L_ANK] + p[R_ANK]) / 2
    # Direction the singer faces in a side view: nose ahead of the ears.
    facing = 1.0 if p[NOSE, 0] >= ear[0] else -1.0

    out: Dict[str, Optional[bool]] = {k: None for k in POSTURE_ISSUES}
    head_ok = _visible(pose, NOSE, L_EAR, R_EAR, L_SH, R_SH)
    torso_ok = _visible(pose, L_SH, R_SH, L_HIP, R_HIP)
    legs_ok = _visible(pose, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)

    if side:
        if head_ok:
            # Ears should sit roughly over the shoulders.
            out["forward_head"] = (ear[0] - sh[0]) * facing > 0.15
        if torso_ok:
            lean = (sh[0] - hip[0]) * facing  # > 0 trunk tips forward, < 0 backward
            out["rounded_shoulders"] = bool(
                lean > 0.20 or (head_ok and (sh[0] - (ear[0] + hip[0]) / 2) * facing > 0.08)
            )
            if legs_ok:
                # Plumb line through the ankles separates "hips pushed forward"
                # (sway back) from "whole trunk leaning back" (flat back).
                hips_ahead = (hip[0] - ank[0]) * facing
                out["sway_back"] = bool(hips_ahead > 0.12 and lean < 0)
                out["flat_back"] = bool((sh[0] - ank[0]) * facing < -0.12 and not out["sway_back"])
                out["weak_abdominals"] = (hip[0] - knee[0]) * facing > 0.12
            else:
                out["flat_back"] = lean < -0.15
    if legs_ok:
        left = _angle(p[L_HIP], p[L_KNEE], p[L_ANK])
        right = _angle(p[R_HIP], p[R_KNEE], p[R_ANK])
        out["bent_knees"] = min(left, right) < 160
    if head_ok and torso_ok:
        # Shrugged shoulders (ear–shoulder gap shrinks) or one shoulder higher.
        gap = sh[1] - ear[1]
        uneven = (not side) and abs(p[L_SH, 1] - p[R_SH, 1]) > 0.10
        out["raised_chest"] = bool(gap < 0.22 or uneven)
    if head_ok:
        # Chin lifted (nose above the ears) or dropped, or — facing the
        # camera — the head tilted sideways (ear line not level).
        chin = p[NOSE, 1] - ear[1]
        tilted = False
        if not side:
            dx, dy = p[L_EAR] - p[R_EAR]
            tilted = math.degrees(math.atan2(abs(dy), abs(dx) + 1e-6)) > 12
        out["bent_neck"] = bool(chin < -0.06 or chin > 0.22 or tilted)
    return out


def analyze_posture(pose: np.ndarray) -> Dict[str, int]:
    """Back-compatible 0/1 labels (unassessable issues count as 0)."""
    return {k: int(bool(v)) for k, v in assess_posture(pose).items()}


class PostureSmoother:
    """Majority vote over the last N frames so live cues don't flicker."""

    def __init__(self, window: int = 15, threshold: float = 0.6):
        self._hist: Deque[Dict[str, Optional[bool]]] = deque(maxlen=window)
        self._thr = threshold

    def update(self, assessment: Optional[Dict[str, Optional[bool]]]) -> List[str]:
        if assessment is not None:
            self._hist.append(assessment)
        if len(self._hist) < max(3, self._hist.maxlen // 3):
            return []
        flagged = []
        for issue in POSTURE_ISSUES:
            votes = [a[issue] for a in self._hist if a.get(issue) is not None]
            if votes and sum(votes) / len(votes) >= self._thr:
                flagged.append(issue)
        return flagged

    def reset(self) -> None:
        self._hist.clear()


# ---------------------------------------------------------------------------
# Whole-video analysis (pre-recorded and recorded performances)
# ---------------------------------------------------------------------------
def analyze_video_posture(
    video_path: str,
    sample_fps: float = 4.0,
    max_frames: int = 300,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Frame-by-frame posture analysis.

    Returns ``{"frames": [...], "poses": ndarray (N, 33, 3), "times": [...],
    "fps": float, "duration": float, "views": Counter}``.  ``frames`` holds the
    per-frame rule assessment for each sampled frame where a person was found.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total > 0 else 0.0
    step = max(1, int(round(fps / sample_fps)))
    if total > 0 and total / step > max_frames:
        step = int(math.ceil(total / max_frames))

    estimator = PoseEstimator(video=False, accurate=True)
    frames: List[Dict[str, Any]] = []
    poses: List[np.ndarray] = []
    sampled = 0
    idx = 0
    try:
        while True:
            if cancelled and cancelled():
                break
            if idx % step:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            sampled += 1
            lm = estimator.detect(frame)
            if lm is not None:
                norm = to_classifier_input(lm)
                frames.append({"t": round(idx / fps, 2), "view": camera_view(norm), "issues": assess_posture(norm)})
                poses.append(norm)
            if progress and total:
                progress(min(1.0, idx / total))
            idx += 1
    finally:
        estimator.close()
        cap.release()

    if duration == 0.0:
        duration = idx / fps
    return {
        "frames": frames,
        "poses": np.stack(poses) if poses else np.zeros((0, 33, 3), np.float32),
        "sampled": sampled,
        "fps": fps,
        "duration": round(duration, 2),
        "views": Counter(f["view"] for f in frames),
    }
