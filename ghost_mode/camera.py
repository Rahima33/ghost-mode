"""
Phase 0 — Camera setup utilities.

Handles opening the webcam, mirroring, a manual FPS counter (timestamp
delta between frames), and a best-effort exposure lock.
"""
import time
import cv2

from . import config


class FPSCounter:
    """Manual FPS counter via timestamp delta between frames.

    This is what drives the "FPS 016.7" style readout — we don't use
    cv2's built-in CAP_PROP_FPS (that reports the camera's *requested*
    rate, not the pipeline's actual achieved rate). Instead we time the
    wall-clock gap between consecutive calls to tick().
    """

    def __init__(self, smoothing=0.9):
        self._last_t = None
        self._fps = 0.0
        self.smoothing = smoothing  # exponential moving average factor

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last_t is None:
            self._last_t = now
            return self._fps
        dt = now - self._last_t
        self._last_t = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self._fps = (self.smoothing * self._fps) + ((1 - self.smoothing) * instant_fps)
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps


def open_camera(index: int = None, width: int = None, height: int = None) -> cv2.VideoCapture:
    """Open the webcam and request a resolution. Also attempts to lock
    auto-exposure (Phase 1 note: webcam auto-exposure/white-balance drift
    is the first thing that breaks the static-patch illusion).
    """
    index = config.CAMERA_INDEX if index is None else index
    width = config.FRAME_WIDTH if width is None else width
    height = config.FRAME_HEIGHT if height is None else height

    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {index}. "
            "Check that a webcam is connected and not in use by another app."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    if config.TRY_LOCK_EXPOSURE:
        _try_lock_exposure(cap)

    return cap


def _try_lock_exposure(cap: cv2.VideoCapture) -> None:
    """Best-effort exposure lock. Behavior is genuinely camera/driver
    dependent (V4L2 vs DirectShow vs AVFoundation all differ, and some
    UVC webcams ignore these properties entirely). We try the common
    V4L2-style values and silently no-op if the backend rejects them —
    this should never crash the app.
    """
    try:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, config.CAP_AUTO_EXPOSURE_MANUAL_VALUE)
        cap.set(cv2.CAP_PROP_EXPOSURE, config.MANUAL_EXPOSURE_VALUE)
    except Exception:
        pass


def read_mirrored(cap: cv2.VideoCapture):
    """Read one frame and mirror it horizontally (selfie-view), matching
    cv2.flip(frame, 1) from the roadmap. Returns (ok, frame).
    """
    ok, frame = cap.read()
    if not ok:
        return ok, frame
    frame = cv2.flip(frame, 1)
    return ok, frame
