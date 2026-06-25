"""
Phase 1 — Static Patch.

Proves the core illusion with ZERO gesture logic. A hardcoded box is
copied from a one-time captured background reference onto every live
frame. If this doesn't look right, the problem is in the patch/exposure
pipeline, not in MediaPipe — debug it here first, in isolation.

Controls:
  b — (re)capture background_ref from the current frame (step out of frame first)
  q / ESC — quit
"""
import sys
import os
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ghost_mode import config
from ghost_mode.camera import open_camera, read_mirrored, FPSCounter


def main():
    cap = open_camera()
    fps_counter = FPSCounter()

    background_ref = None
    x1, y1, x2, y2 = config.STATIC_BOX

    print("Phase 1 — Static Patch")
    print("Step out of frame, then press 'b' to capture the background reference.")
    print("Press 'q' or ESC to quit.\n")

    while True:
        ok, frame = read_mirrored(cap)
        if not ok:
            print("Failed to read from camera.")
            break

        fps = fps_counter.tick()
        h, w = frame.shape[:2]
        bx1, by1, bx2, by2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)

        display = frame.copy()

        if background_ref is not None:
            # --- THE WHOLE TRICK ---
            display[by1:by2, bx1:bx2] = background_ref[by1:by2, bx1:bx2]
            # ------------------------
            cv2.rectangle(display, (bx1, by1), (bx2, by2), (60, 220, 130), 2)
            status = "PATCH ACTIVE"
            color = (60, 220, 130)
        else:
            cv2.rectangle(display, (bx1, by1), (bx2, by2), (50, 50, 230), 2)
            status = "NO BACKGROUND CAPTURED — press 'b'"
            color = (50, 50, 230)

        cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(display, f"FPS {fps:05.1f}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)

        cv2.imshow(config.WINDOW_NAME + " — Phase 1", display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('b'):
            background_ref = frame.copy()
            print("Background reference captured.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
