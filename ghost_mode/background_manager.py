"""
Phase 5 — Background Drift Robustness.

Implements all three strategies from the roadmap as a single switchable
class, selected via config.DRIFT_STRATEGY:

  - "exposure_lock"      : no runtime logic needed here — handled in
                            camera.py at capture time. This class becomes
                            a no-op pass-through.
  - "running_average"    : background_ref slowly blends toward the live
                            frame, but ONLY in pixels currently outside
                            the portal box, so we never contaminate the
                            reference with the person's own pixels.
  - "periodic_recapture" : auto re-grab background_ref whenever the
                            portal has been fully CLOSED for a while AND
                            a simple frame-diff heuristic says the scene
                            in front of the camera is empty/static.
  - "off"                : background_ref is captured once and never
                            updated (this is Phase 1 behavior).
"""
import numpy as np
import cv2

from . import config


class BackgroundManager:
    def __init__(self, strategy=None):
        self.strategy = strategy or config.DRIFT_STRATEGY
        self.background_ref = None
        self.selected_box = None

        # periodic_recapture bookkeeping
        self._closed_streak = 0
        self._cooldown = 0
        self._prev_gray = None

    @staticmethod
    def _clamp_box(box, frame_shape):
        if box is None:
            return None
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = box
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def capture(self, frame_bgr, source_box=None):
        """Explicit (re)capture, e.g. on 'b' keypress or first frame.

        If source_box is provided, later stretched portals reuse only that
        selected patch and scale it into the current portal box.
        """
        self.background_ref = frame_bgr.copy()
        self.selected_box = self._clamp_box(source_box, frame_bgr.shape)
        self._cooldown = config.RECAPTURE_COOLDOWN_FRAMES  # avoid immediate re-trigger

    def has_background(self):
        return self.background_ref is not None

    def render_for_box(self, frame_shape, portal_box, base_frame=None):
        """Return a full-frame background image for compositing.

        With a selected_box, only that captured source patch is resized into
        portal_box. Pixels outside portal_box come from base_frame so mask blur
        cannot reveal unrelated captured screen areas around the edge.
        """
        if self.background_ref is None:
            return None
        if self.selected_box is None or portal_box is None:
            return self.background_ref

        src_box = self._clamp_box(self.selected_box, self.background_ref.shape)
        dst_box = self._clamp_box(portal_box, frame_shape)
        if src_box is None or dst_box is None:
            return self.background_ref

        if base_frame is not None:
            rendered = base_frame.copy()
        else:
            rendered = np.zeros(frame_shape, dtype=self.background_ref.dtype)

        sx1, sy1, sx2, sy2 = src_box
        dx1, dy1, dx2, dy2 = dst_box
        patch = self.background_ref[sy1:sy2, sx1:sx2]
        resized = cv2.resize(patch, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_LINEAR)
        rendered[dy1:dy2, dx1:dx2] = resized
        return rendered

    def update(self, frame_bgr, portal_box, portal_state):
        """Call once per frame. Mutates self.background_ref in place
        depending on the configured strategy. portal_state is the string
        from PortalState (CLOSED/OPENING/OPEN/CLOSING).
        """
        if self.background_ref is None:
            return

        if self.strategy == "running_average":
            self._update_running_average(frame_bgr, portal_box)
        elif self.strategy == "periodic_recapture":
            self._update_periodic_recapture(frame_bgr, portal_state)
        # "exposure_lock" and "off" -> intentionally no-op here.

    # -- running_average -----------------------------------------------
    def _update_running_average(self, frame_bgr, portal_box):
        h, w = frame_bgr.shape[:2]
        outside_mask = np.ones((h, w), dtype=np.float32)

        if portal_box is not None:
            x1, y1, x2, y2 = portal_box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                outside_mask[y1:y2, x1:x2] = 0.0

        source_box = self._clamp_box(self.selected_box, frame_bgr.shape)
        if source_box is not None:
            x1, y1, x2, y2 = source_box
            outside_mask[y1:y2, x1:x2] = 0.0

        alpha = config.RUNNING_AVERAGE_ALPHA
        a = (outside_mask * alpha)[..., None]

        bg_f = self.background_ref.astype(np.float32)
        frame_f = frame_bgr.astype(np.float32)
        blended = a * frame_f + (1.0 - a) * bg_f
        self.background_ref = np.clip(blended, 0, 255).astype(np.uint8)

    # -- periodic_recapture ----------------------------------------------
    def _update_periodic_recapture(self, frame_bgr, portal_state):
        if self._cooldown > 0:
            self._cooldown -= 1

        if portal_state == "CLOSED":
            self._closed_streak += 1
        else:
            self._closed_streak = 0

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            motion_score = float(np.mean(diff))
        else:
            motion_score = float("inf")  # don't trust the very first frame

        self._prev_gray = gray

        ready_to_recapture = (
            self._closed_streak >= config.RECAPTURE_WHEN_CLOSED_FRAMES
            and self._cooldown <= 0
            and motion_score < config.RECAPTURE_MOTION_THRESHOLD
        )

        if ready_to_recapture:
            self.capture(frame_bgr, source_box=self.selected_box)
            self._closed_streak = 0
