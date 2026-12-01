"""
recording.py — capture a live performance (camera frames + microphone).

The live screen previously only showed the camera: nothing was recorded, so
"get critique through a live recording" (app flow) was impossible.

* Video is written on a fixed-rate timeline (frames are repeated or dropped
  to match wall-clock time) so the file duration matches the real
  performance even though webcam frame rates fluctuate.
* Audio is captured with ``sounddevice`` when it is installed and a
  microphone is available; otherwise the recording is video-only and the
  vocal analysis is skipped with an explanation.
"""

from __future__ import annotations

import os
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

AUDIO_SAMPLE_RATE = 44100


def microphone_available() -> Tuple[bool, str]:
    try:
        import sounddevice as sd  # noqa: F401
    except ImportError:
        return False, "Microphone capture needs the 'sounddevice' package (pip install sounddevice)."
    except OSError:
        return False, ("Microphone capture needs the PortAudio library "
                       "(on Debian/Ubuntu: sudo apt install libportaudio2).")
    try:
        sd.query_devices(kind="input")
    except Exception:
        return False, "No microphone was found."
    return True, ""


class PerformanceRecorder:
    def __init__(self, out_dir: str, fps: float = 15.0, record_audio: bool = True):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.fps = fps
        self.video_path = os.path.join(out_dir, "performance.mp4")
        self.audio_path: Optional[str] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._start = 0.0
        self._written = 0
        self._lock = threading.Lock()
        self._audio_chunks: List[np.ndarray] = []
        self._stream = None
        self._closed = False
        self.audio_error = ""
        self._want_audio = record_audio

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        self._start = time.monotonic()
        if self._want_audio:
            ok, reason = microphone_available()
            if not ok:
                self.audio_error = reason
                return
            try:
                import sounddevice as sd

                def _callback(indata, frames, t, status):  # runs on PortAudio thread
                    self._audio_chunks.append(indata.copy())

                self._stream = sd.InputStream(
                    samplerate=AUDIO_SAMPLE_RATE, channels=1, dtype="float32", callback=_callback
                )
                self._stream.start()
            except Exception as exc:
                self._stream = None
                self.audio_error = f"Could not open the microphone: {exc}"

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start if self._start else 0.0

    def write(self, frame_bgr: np.ndarray) -> None:
        """Add a frame; repeats/drops frames so the video keeps real time."""
        with self._lock:
            if self._closed:
                return
            if self._writer is None:
                h, w = frame_bgr.shape[:2]
                self._writer = cv2.VideoWriter(
                    self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
                )
                if not self._writer.isOpened():
                    raise RuntimeError("Could not create the recording file.")
            target = int(self.elapsed * self.fps) + 1
            while self._written < target:
                self._writer.write(frame_bgr)
                self._written += 1

    def stop(self) -> Tuple[Optional[str], Optional[str]]:
        """Finish both tracks; returns (video_path, audio_path or None)."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        with self._lock:
            self._closed = True
            if self._writer is not None:
                self._writer.release()
                self._writer = None
        if self._audio_chunks:
            try:
                import soundfile as sf

                audio = np.concatenate(self._audio_chunks, axis=0)
                self.audio_path = os.path.join(self.out_dir, "performance.wav")
                sf.write(self.audio_path, audio, AUDIO_SAMPLE_RATE)
            except Exception as exc:
                self.audio_error = f"Could not save the audio: {exc}"
                self.audio_path = None
        video = self.video_path if self._written > 0 and os.path.exists(self.video_path) else None
        return video, self.audio_path
