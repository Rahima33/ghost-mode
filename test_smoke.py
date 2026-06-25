"""
Synthetic smoke test: exercises the full pipeline logic (hand tracking,
face tracking, state machine, compositing, background drift, HUD,
segmentation) against generated frames, WITHOUT a real webcam. This
can't validate visual quality, but it proves there are no crashes,
shape mismatches, or API misuse across phases.
"""
import sys
import numpy as np
import cv2

sys.path.insert(0, '.')

from ghost_mode import config
from ghost_mode.camera import FPSCounter
from ghost_mode.hand_tracking import PinchDetector
from ghost_mode.face_tracking import FaceAnchor, PortalState, StretchState
from ghost_mode.compositing import build_box_mask, composite, protect_hands
from ghost_mode.background_manager import BackgroundManager
from ghost_mode.segmentation import SegmentationMask
from ghost_mode import hud as hud_module


class _Landmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def _make_hand_landmarks(extended=True):
    lm = [_Landmark(0.0, 0.0) for _ in range(21)]
    lm[config.LM_WRIST] = _Landmark(0.5, 0.9)
    lm[config.LM_MIDDLE_MCP] = _Landmark(0.5, 0.65)
    for pip_idx, tip_idx, x in (
        (config.LM_INDEX_PIP, config.LM_INDEX_TIP, 0.35),
        (config.LM_MIDDLE_PIP, config.LM_MIDDLE_TIP, 0.47),
        (config.LM_RING_PIP, config.LM_RING_TIP, 0.59),
        (config.LM_PINKY_PIP, config.LM_PINKY_TIP, 0.71),
    ):
        lm[pip_idx] = _Landmark(x, 0.62)
        lm[tip_idx] = _Landmark(x, 0.30 if extended else 0.74)
    return lm


def run_gesture_unit_tests():
    assert PinchDetector._count_extended_fingers(_make_hand_landmarks(True)) == 4
    assert PinchDetector._count_extended_fingers(_make_hand_landmarks(False)) == 0

    stretch = StretchState(close_hold_frames=2)
    stretch.is_locked = True
    stretch.locked_box = (10, 10, 100, 100)

    box, locked = stretch.update({"hands": [{"pinching": False, "open_palm": False}]}, (480, 640, 3))
    assert locked is True and box == (10, 10, 100, 100)

    box, locked = stretch.update({"hands": [{"pinching": False, "open_palm": True}]}, (480, 640, 3))
    assert locked is True and box == (10, 10, 100, 100)

    box, locked = stretch.update({"hands": [{"pinching": False, "open_palm": True}]}, (480, 640, 3))
    assert locked is False and box is None


def run_background_roi_tests():
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    frame[:, :] = (250, 0, 0)      # loud outside color that must not leak into stretch
    frame[30:50, 30:50] = (0, 200, 40)
    live = np.zeros_like(frame)

    bg_manager = BackgroundManager()
    bg_manager.capture(frame, source_box=(30, 30, 50, 50))
    rendered = bg_manager.render_for_box(frame.shape, (5, 5, 65, 65), base_frame=live)

    assert bg_manager.selected_box == (30, 30, 50, 50)
    assert np.array_equal(rendered[0, 0], live[0, 0])
    assert rendered[10:60, 10:60, 1].mean() > 150
    assert rendered[10:60, 10:60, 0].mean() < 80


def make_synthetic_frame(w=640, h=480, noise=True):
    """A plausible-looking frame: gradient background + optional noise,
    so MediaPipe has *something* to run inference on without crashing,
    even though it won't realistically detect hands/faces on noise.
    """
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        frame[y, :, :] = int(40 + 60 * (y / h))
    if noise:
        n = np.random.randint(0, 15, (h, w, 3), dtype=np.uint8)
        frame = cv2.add(frame, n)
    return frame


def run_smoke_test(n_frames=40):
    fps_counter = FPSCounter()
    pinch_detector = PinchDetector()
    face_anchor = FaceAnchor()
    portal_state_machine = PortalState()
    bg_manager = BackgroundManager()
    segmenter = SegmentationMask()

    use_segmentation = False
    errors = []

    try:
        for i in range(n_frames):
            frame = make_synthetic_frame()
            live_frame = frame.copy()

            fps = fps_counter.tick()

            hand_result = pinch_detector.process(frame, draw=True)
            assert "any_pinching" in hand_result
            assert "hands" in hand_result
            assert "any_open_palm" in hand_result

            portal_box = face_anchor.get_box(frame)
            # portal_box may legitimately be None (no face) — that's fine.

            want_open = (i % 20) < 10  # force-toggle to exercise both directions
            state, progress = portal_state_machine.update(want_open=want_open)
            assert state in ("CLOSED", "OPENING", "OPEN", "CLOSING")
            assert 0.0 <= progress <= 1.0

            if i == 0:
                bg_manager.capture(frame)

            bg_manager.update(frame, portal_box, state)

            if bg_manager.has_background() and progress > 0.0:
                if use_segmentation:
                    mask = segmenter.get_mask(frame, portal_box=portal_box)
                else:
                    mask = build_box_mask(frame.shape, portal_box)
                assert mask.shape == frame.shape[:2]

                out = composite(frame, bg_manager.background_ref, mask, progress=progress)
                assert out.shape == frame.shape
                assert out.dtype == np.uint8

                out = protect_hands(out, live_frame, hand_result)
                assert out.shape == frame.shape
                frame = out

            hud_module.draw_hud(
                frame,
                fps=fps,
                portal_state=state,
                progress=progress,
                hands_result=hand_result,
                segmentation_mode=use_segmentation,
                drift_strategy=bg_manager.strategy,
                background_captured=bg_manager.has_background(),
            )

            # exercise the segmentation path and drift-strategy switching too
            if i == 15:
                use_segmentation = True
            if i == 25:
                bg_manager.strategy = "periodic_recapture"
            if i == 30:
                bg_manager.strategy = "exposure_lock"

        print(f"OK — {n_frames} synthetic frames processed without error.")
        print(f"Final state: {state}, progress={progress:.2f}, fps={fps:.1f}")
        return True

    except Exception as e:
        import traceback
        traceback.print_exc()
        errors.append(str(e))
        return False

    finally:
        pinch_detector.close()
        face_anchor.close()
        segmenter.close()


if __name__ == "__main__":
    run_gesture_unit_tests()
    run_background_roi_tests()
    ok = run_smoke_test()
    sys.exit(0 if ok else 1)
