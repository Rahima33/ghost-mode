"""
Phase 2 — Hand Tracking & Pinch Gesture.

A reusable PinchDetector wraps MediaPipe Hands. Pinch metric is the
thumb-tip <-> index-tip distance, normalized by a stable hand-size
reference (wrist <-> middle-MCP distance) so the threshold doesn't
depend on how close the hand is to the camera. Hysteresis (two
different thresholds for "started" vs "released") prevents flicker
right at the boundary.
"""
import math
import mediapipe as mp
import cv2

from . import config


class PinchDetector:
    def __init__(self,
                 max_num_hands=None,
                 detection_confidence=None,
                 tracking_confidence=None):
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self.hands = self._mp_hands.Hands(
            static_image_mode=False,
            model_complexity=1,
            max_num_hands=max_num_hands or config.MAX_NUM_HANDS,
            min_detection_confidence=detection_confidence or config.HAND_DETECTION_CONFIDENCE,
            min_tracking_confidence=tracking_confidence or config.HAND_TRACKING_CONFIDENCE,
        )

        # Per-hand pinch state, keyed by hand index, for hysteresis.
        # True = currently in "pinched/active" state.
        self._pinch_state = {}

    def close(self):
        self.hands.close()

    @staticmethod
    def _dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    @classmethod
    def _count_extended_fingers(cls, lm):
        wrist = lm[config.LM_WRIST]
        finger_joints = (
            (config.LM_INDEX_PIP, config.LM_INDEX_TIP),
            (config.LM_MIDDLE_PIP, config.LM_MIDDLE_TIP),
            (config.LM_RING_PIP, config.LM_RING_TIP),
            (config.LM_PINKY_PIP, config.LM_PINKY_TIP),
        )

        extended = 0
        for pip_idx, tip_idx in finger_joints:
            pip_dist = cls._dist(wrist, lm[pip_idx])
            tip_dist = cls._dist(wrist, lm[tip_idx])
            if tip_dist > pip_dist * config.OPEN_PALM_EXTENSION_RATIO:
                extended += 1
        return extended

    def draw_landmarks(self, frame_bgr, hand_result):
        if not config.DRAW_HAND_LANDMARKS or not hand_result:
            return frame_bgr

        for hand in hand_result.get("hands", []):
            landmarks = hand.get("landmarks")
            if landmarks is None:
                continue
            self._mp_drawing.draw_landmarks(
                frame_bgr,
                landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_styles.get_default_hand_landmarks_style(),
                self._mp_styles.get_default_hand_connections_style(),
            )
        return frame_bgr

    def process(self, frame_bgr, draw=True):
        """Run hand detection on a BGR frame.

        Returns a dict:
          {
                        "any_pinching": bool,          # True if ANY tracked hand is pinching
                        "all_pinching": bool,          # True if EVERY currently-detected hand is pinching
                        "any_open_palm": bool,         # True if ANY tracked hand is an open palm
            "hands": [
                             {
                                 "pinching": bool,
                                 "open_palm": bool,
                                 "extended_fingers": int,
                                 "ratio": float,
                                 "landmarks": <NormalizedLandmarkList>,
                                 "label": "Left" | "Right" | None,
                                 "pinch_point_norm": (x, y),
                             },
               ...
            ]
          }
        Drawing (landmark skeleton) happens in-place on frame_bgr if draw=True.

                Note on hand identity: MediaPipe's multi_hand_landmarks list order is
                detection order, NOT a persistent ID. We use multi_handedness
                ("Left"/"Right") as the stable key wherever hand identity matters
                across frames. Handedness is computed by MediaPipe assuming a mirrored
                selfie-view image, which matches read_mirrored() in camera.py.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)

        out = {"any_pinching": False, "all_pinching": False, "any_open_palm": False, "hands": []}

        if not results.multi_hand_landmarks:
            self._pinch_state.clear()
            return out

        handedness_list = results.multi_handedness or []

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
            lm = hand_landmarks.landmark

            thumb_tip = lm[config.LM_THUMB_TIP]
            index_tip = lm[config.LM_INDEX_TIP]
            wrist = lm[config.LM_WRIST]
            middle_mcp = lm[config.LM_MIDDLE_MCP]

            pinch_dist = self._dist(thumb_tip, index_tip)
            hand_size = self._dist(wrist, middle_mcp)
            # Guard against division by zero on a degenerate landmark frame.
            ratio = pinch_dist / hand_size if hand_size > 1e-6 else 1.0

            label = None
            if idx < len(handedness_list) and handedness_list[idx].classification:
                label = handedness_list[idx].classification[0].label

            state_key = label if label is not None else idx

            prev = self._pinch_state.get(state_key, False)
            if prev:
                # Currently pinching -> needs to exceed the *open* threshold to release.
                is_pinching = ratio < config.PINCH_OPEN_RATIO
            else:
                # Currently open -> needs to drop below the *close* threshold to engage.
                is_pinching = ratio < config.PINCH_CLOSE_RATIO

            self._pinch_state[state_key] = is_pinching

            extended_fingers = self._count_extended_fingers(lm)
            is_open_palm = (
                not is_pinching
                and extended_fingers >= config.OPEN_PALM_MIN_EXTENDED_FINGERS
            )

            pinch_point_norm = (
                (thumb_tip.x + index_tip.x) / 2.0,
                (thumb_tip.y + index_tip.y) / 2.0,
            )

            out["hands"].append({
                "pinching": is_pinching,
                "open_palm": is_open_palm,
                "extended_fingers": extended_fingers,
                "ratio": ratio,
                "landmarks": hand_landmarks,
                "label": label,
                "pinch_point_norm": pinch_point_norm,
            })
            if is_pinching:
                out["any_pinching"] = True
            if is_open_palm:
                out["any_open_palm"] = True

        out["all_pinching"] = bool(out["hands"]) and all(h["pinching"] for h in out["hands"])

        if draw:
            self.draw_landmarks(frame_bgr, out)

        return out


def main():
    """Standalone test: shows hand landmarks and prints PINCH to console."""
    import sys
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ghost_mode.camera import open_camera, read_mirrored, FPSCounter

    cap = open_camera()
    fps_counter = FPSCounter()
    detector = PinchDetector()

    print("Phase 2 — Hand Tracking & Pinch Gesture")
    print("Pinch thumb+index together. Watch the window and terminal. Press 'q' to quit.\n")

    try:
        while True:
            ok, frame = read_mirrored(cap)
            if not ok:
                print("Failed to read from camera.")
                break

            fps = fps_counter.tick()
            result = detector.process(frame, draw=True)
            if result["any_pinching"]:
                print("PINCH")

            h = frame.shape[0]
            label = "PINCH" if result["any_pinching"] else "open"
            color = (60, 220, 130) if result["any_pinching"] else (230, 230, 230)
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"FPS {fps:05.1f}", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)

            cv2.imshow(config.WINDOW_NAME + " — Phase 2", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
