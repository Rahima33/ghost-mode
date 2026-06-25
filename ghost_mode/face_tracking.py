"""
Phase 3 — Dynamic Portal Position: face anchor.

The portal box tracks the face (hands are busy pinching), recomputed
every frame from MediaPipe Face Detection. Scaled up around the face
center to cover head+shoulders rather than a tight face crop, with a
short grace period so a brief detection dropout doesn't make the
portal vanish/snap.
"""
import mediapipe as mp

from . import config


class FaceAnchor:
    def __init__(self, detection_confidence=None):
        self._mp_face = mp.solutions.face_detection
        self.detector = self._mp_face.FaceDetection(
            model_selection=1,  # 1 = full-range model, better for varied distances
            min_detection_confidence=detection_confidence or config.FACE_DETECTION_CONFIDENCE,
        )
        self._last_box = None       # last known good (x1, y1, x2, y2) in pixel coords
        self._lost_frames = 0

    def close(self):
        self.detector.close()

    def get_box(self, frame_bgr):
        """Returns a scaled-up (x1, y1, x2, y2) portal box in pixel
        coordinates anchored to the detected face, or the last known box
        during a brief dropout, or None if no face has ever been seen /
        the grace period has expired.
        """
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1]  # BGR->RGB without an extra cv2 call
        results = self.detector.process(rgb)

        if results.detections:
            self._lost_frames = 0
            # Use the highest-confidence detection.
            detection = max(
                results.detections,
                key=lambda d: d.score[0] if d.score else 0.0,
            )
            bbox = detection.location_data.relative_bounding_box

            fx1 = bbox.xmin * w
            fy1 = bbox.ymin * h
            fw = bbox.width * w
            fh = bbox.height * h
            fx2 = fx1 + fw
            fy2 = fy1 + fh

            cx = fx1 + fw / 2.0
            cy = fy1 + fh / 2.0

            new_w = fw * config.PORTAL_SCALE_W
            new_h = fh * config.PORTAL_SCALE_H
            cy += new_h * config.PORTAL_VERTICAL_SHIFT

            x1 = int(max(0, cx - new_w / 2.0))
            y1 = int(max(0, cy - new_h / 2.0))
            x2 = int(min(w, cx + new_w / 2.0))
            y2 = int(min(h, cy + new_h / 2.0))

            self._last_box = (x1, y1, x2, y2)
            return self._last_box

        # No face this frame.
        self._lost_frames += 1
        if self._last_box is not None and self._lost_frames <= config.FACE_LOST_GRACE_FRAMES:
            return self._last_box
        return None


class PortalState:
    """CLOSED -> OPENING -> OPEN -> CLOSING -> CLOSED state machine.

    `progress` is a float in [0, 1] representing how "open" the portal
    currently is — this is what the demo's "12%" / "100%" progress bar
    tracks. Driving the *blend strength* off this value (rather than a
    binary flag) is what makes Phase 4's compositing animate smoothly
    instead of snapping.
    """
    CLOSED = "CLOSED"
    OPENING = "OPENING"
    OPEN = "OPEN"
    CLOSING = "CLOSING"

    def __init__(self, transition_frames=None):
        self.transition_frames = transition_frames or config.TRANSITION_FRAMES
        self.state = self.CLOSED
        self.progress = 0.0  # 0.0 = fully closed/invisible-effect-off, 1.0 = fully open

    def update(self, want_open: bool):
        step = 1.0 / max(1, self.transition_frames)

        if want_open:
            if self.state in (self.CLOSED, self.OPENING):
                self.state = self.OPENING
                self.progress = min(1.0, self.progress + step)
                if self.progress >= 1.0:
                    self.state = self.OPEN
            elif self.state == self.CLOSING:
                # Reverse direction mid-transition rather than snapping.
                self.state = self.OPENING
                self.progress = min(1.0, self.progress + step)
                if self.progress >= 1.0:
                    self.state = self.OPEN
            else:  # OPEN
                self.progress = 1.0
        else:
            if self.state in (self.OPEN, self.CLOSING):
                self.state = self.CLOSING
                self.progress = max(0.0, self.progress - step)
                if self.progress <= 0.0:
                    self.state = self.CLOSED
            elif self.state == self.OPENING:
                self.state = self.CLOSING
                self.progress = max(0.0, self.progress - step)
                if self.progress <= 0.0:
                    self.state = self.CLOSED
            else:  # CLOSED
                self.progress = 0.0

        return self.state, self.progress


class StretchState:
    """Two-hand stretch gesture layered on top of the normal face anchor.

    While both tracked hands are pinching, the portal box is computed live
    from the two hands' pinch points. The instant we drop below two
    simultaneous pinches, the portal locks open at its last stretched box.
    A locked portal closes only after an open-palm hold.
    """

    def __init__(self, min_box_px=None, close_hold_frames=None):
        self.min_box_px = min_box_px or config.STRETCH_MIN_BOX_PX
        self.close_hold_frames = close_hold_frames or config.STRETCH_CLOSE_HOLD_FRAMES

        self.is_stretching = False
        self.is_locked = False
        self.locked_box = None
        self._open_palm_streak = 0

    @staticmethod
    def _box_from_two_points(p1_px, p2_px, min_size):
        x1, y1 = p1_px
        x2, y2 = p2_px
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1
        if x2 - x1 < min_size:
            cx = (x1 + x2) / 2.0
            x1, x2 = cx - min_size / 2.0, cx + min_size / 2.0
        if y2 - y1 < min_size:
            cy = (y1 + y2) / 2.0
            y1, y2 = cy - min_size / 2.0, cy + min_size / 2.0
        return (int(x1), int(y1), int(x2), int(y2))

    def update(self, hand_result, frame_shape):
        """Return (portal_box_or_None, is_locked)."""
        h, w = frame_shape[:2]
        hands = hand_result.get("hands", [])
        n_hands = len(hands)
        n_pinching = sum(1 for hd in hands if hd["pinching"])
        n_open_palms = sum(1 for hd in hands if hd.get("open_palm", False))

        if self.is_locked:
            if n_open_palms > 0 and n_pinching == 0:
                self._open_palm_streak += 1
            elif n_hands == 0:
                # Brief hand dropout should not immediately cancel a valid open-palm hold.
                pass
            else:
                self._open_palm_streak = 0

            if self._open_palm_streak >= self.close_hold_frames:
                self.is_locked = False
                self.locked_box = None
                self._open_palm_streak = 0
                return None, False

            return self.locked_box, True

        if n_hands >= 2 and n_pinching >= 2:
            pinching_hands = [hd for hd in hands if hd["pinching"]][:2]
            p1 = pinching_hands[0]["pinch_point_norm"]
            p2 = pinching_hands[1]["pinch_point_norm"]
            p1_px = (p1[0] * w, p1[1] * h)
            p2_px = (p2[0] * w, p2[1] * h)

            self.is_stretching = True
            box = self._box_from_two_points(p1_px, p2_px, self.min_box_px)
            self.locked_box = box
            return box, False

        if self.is_stretching:
            self.is_stretching = False
            if self.locked_box is not None:
                self.is_locked = True
                self._open_palm_streak = 0
                return self.locked_box, True

        return None, False
