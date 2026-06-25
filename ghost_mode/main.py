"""
Ghost Mode — full pipeline (Phases 0–7 wired together, plus a two-hand
stretch gesture).

Single pinch (one hand): opens/closes the selected default portal box.

Two-hand pinch: each hand's pinch point becomes a corner of the portal,
and the box stretches live between them as you move your hands. Release
both hands and the portal locks open at that size/position until you
close it with an open-palm hold.

Controls:
    b — (re)capture the background reference (step out of frame first)
    r — reset to WAITING FOR BACKGROUND and clear the captured reference
    s — toggle box-mask mode vs selfie-segmentation mode (Phase 7)
    d — cycle the background-drift strategy (Phase 5)
    q / ESC — quit

Run with:  python -m ghost_mode.main
"""
import argparse
import cv2

from . import config
from .camera import open_camera, read_mirrored, FPSCounter
from .hand_tracking import PinchDetector
from .face_tracking import PortalState, StretchState
from .compositing import build_box_mask, composite, protect_hands
from .background_manager import BackgroundManager
from .segmentation import SegmentationMask
from . import hud as hud_module

DRIFT_CYCLE = ["running_average", "periodic_recapture", "exposure_lock", "off"]


def _centered_box(frame_shape, box_w, box_h):
    h, w = frame_shape[:2]
    cx = w // 2
    cy = h // 2
    x1 = max(0, cx - box_w // 2)
    y1 = max(0, cy - box_h // 2)
    x2 = min(w, x1 + box_w)
    y2 = min(h, y1 + box_h)
    return x1, y1, x2, y2


def parse_args():
    p = argparse.ArgumentParser(description="Ghost Mode")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX,
                    help="Camera index (default: %(default)s)")
    p.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    p.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    p.add_argument("--segmentation", action="store_true",
                    help="Start in selfie-segmentation mode instead of box mode")
    p.add_argument("--no-hud", action="store_true", help="Disable HUD overlay")
    return p.parse_args()


def main():
    args = parse_args()

    cap = open_camera(index=args.camera, width=args.width, height=args.height)
    fps_counter = FPSCounter()

    pinch_detector = PinchDetector()
    portal_state_machine = PortalState()
    stretch_state = StretchState()
    bg_manager = BackgroundManager()
    segmenter = SegmentationMask()

    use_segmentation = args.segmentation or config.USE_SEGMENTATION
    show_hud = not args.no_hud
    default_portal_box = None

    print(__doc__)

    try:
        while True:
            ok, frame = read_mirrored(cap)
            if not ok:
                print("Failed to read from camera.")
                break

            fps = fps_counter.tick()
            live_frame = frame.copy()  # untouched copy, needed for hand-occlusion protect

            # --- Phase 2: hands / pinch ---
            hand_result = pinch_detector.process(live_frame, draw=False)

            if not bg_manager.has_background():
                portal_box = _centered_box(frame.shape, config.WAITING_BOX_W, config.WAITING_BOX_H)
                default_portal_box = portal_box
                state, progress = "WAITING FOR BACKGROUND", 0.0
                # Keep the live pipeline warm, but do not let pinches drive the portal yet.
                portal_state_machine.state = PortalState.CLOSED
                portal_state_machine.progress = 0.0
                stretch_state.is_stretching = False
                stretch_state.is_locked = False
                stretch_state.locked_box = None
                stretch_state._open_palm_streak = 0
            else:
                stretch_box, is_locked = stretch_state.update(hand_result, frame.shape)

                if stretch_box is not None:
                    portal_box = stretch_box
                    if is_locked:
                        portal_state_machine.state = PortalState.OPEN
                        portal_state_machine.progress = 1.0
                        state, progress = "LOCKED", 1.0
                    else:
                        state, progress = "STRETCHING", 1.0
                else:
                    portal_box = (
                        bg_manager.selected_box
                        or default_portal_box
                        or _centered_box(frame.shape, config.WAITING_BOX_W, config.WAITING_BOX_H)
                    )
                    state, progress = portal_state_machine.update(want_open=hand_result["any_pinching"])

            # --- Phase 5: background drift handling (before compositing,
            # so this frame's compositing reads the freshly-updated ref) ---
            bg_manager.update(frame, portal_box, state)

            # --- Phase 4 / 7: build mask + composite ---
            if bg_manager.has_background() and progress > 0.0:
                if use_segmentation:
                    mask = segmenter.get_mask(frame, portal_box=portal_box)
                else:
                    mask = build_box_mask(frame.shape, portal_box)

                background_frame = bg_manager.render_for_box(frame.shape, portal_box, base_frame=frame)
                frame = composite(frame, background_frame, mask, progress=progress)

                if config.HAND_OCCLUSION_PROTECT:
                    frame = protect_hands(frame, live_frame, hand_result)

            if portal_box is not None:
                x1, y1, x2, y2 = portal_box
                border_color = (
                    config.WAITING_BORDER_COLOR
                    if state == "WAITING FOR BACKGROUND"
                    else config.PORTAL_BORDER_COLOR
                )
                border_thickness = (
                    config.WAITING_BORDER_THICKNESS
                    if state == "WAITING FOR BACKGROUND"
                    else config.PORTAL_BORDER_THICKNESS
                )
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    border_color,
                    border_thickness,
                )

            if config.DRAW_HAND_LANDMARKS:
                pinch_detector.draw_landmarks(frame, hand_result)

            # --- Phase 6: HUD ---
            if show_hud:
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

            cv2.imshow(config.WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('b'):
                capture_box = portal_box or _centered_box(live_frame.shape, config.WAITING_BOX_W, config.WAITING_BOX_H)
                default_portal_box = capture_box
                bg_manager.capture(live_frame, source_box=capture_box)
                portal_state_machine.state = PortalState.CLOSED
                portal_state_machine.progress = 0.0
                stretch_state.is_stretching = False
                stretch_state.is_locked = False
                stretch_state.locked_box = None
                stretch_state._open_palm_streak = 0
                print("Background reference (re)captured.")
            elif key == ord('r'):
                bg_manager.background_ref = None
                bg_manager.selected_box = None
                default_portal_box = None
                portal_state_machine.state = PortalState.CLOSED
                portal_state_machine.progress = 0.0
                stretch_state.is_stretching = False
                stretch_state.is_locked = False
                stretch_state.locked_box = None
                stretch_state._open_palm_streak = 0
                print("Reset to WAITING FOR BACKGROUND.")
            elif key == ord('s'):
                use_segmentation = not use_segmentation
                print(f"Segmentation mode: {use_segmentation}")
            elif key == ord('d'):
                idx = DRIFT_CYCLE.index(bg_manager.strategy) if bg_manager.strategy in DRIFT_CYCLE else 0
                bg_manager.strategy = DRIFT_CYCLE[(idx + 1) % len(DRIFT_CYCLE)]
                print(f"Drift strategy: {bg_manager.strategy}")

    finally:
        pinch_detector.close()
        segmenter.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
