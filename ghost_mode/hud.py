"""
Phase 6 — HUD / Polish.

Terminal-style overlay: title bar, mode tag, PORTAL ACTIVE flag,
hands-detected count, pinch confidence value, a progress bar for portal
open-ness, and a bottom status bar. All cv2.putText / cv2.rectangle —
no external UI library.
"""
import cv2
import numpy as np

from . import config

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _translucent_rect(img, pt1, pt2, color, alpha):
    """Draw a filled rectangle blended into the image at the given alpha,
    rather than a fully opaque overlay — gives the HUD panels a "glass"
    look instead of stomping the video feed underneath.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return
    sub = img[y1:y2, x1:x2]
    overlay = np.full_like(sub, color, dtype=np.uint8)
    blended = cv2.addWeighted(overlay, alpha, sub, 1 - alpha, 0)
    img[y1:y2, x1:x2] = blended


def draw_hud(frame, *, fps, portal_state, progress, hands_result,
             segmentation_mode=False, drift_strategy="", background_captured=True):
    """Draws the full HUD in place on `frame` and returns it."""
    h, w = frame.shape[:2]
    accent = config.HUD_ACCENT_COLOR
    text_color = config.HUD_TEXT_COLOR
    warn = config.HUD_WARN_COLOR

    # --- Top title bar ---
    _translucent_rect(frame, (0, 0), (w, 46), config.HUD_BG_COLOR, config.HUD_ALPHA)
    cv2.putText(frame, "GHOST MODE", (14, 30), FONT, 0.8, accent, 2)

    mode_label = "SEGMENTATION" if segmentation_mode else "BOX"
    mode_text = f"MODE: {mode_label}"
    (tw, _), _ = cv2.getTextSize(mode_text, FONT, 0.55, 1)
    cv2.putText(frame, mode_text, (w - tw - 160, 30), FONT, 0.55, text_color, 1)

    portal_active = portal_state in ("OPEN", "OPENING", "STRETCHING", "LOCKED")
    if portal_state == "WAITING FOR BACKGROUND":
        flag_text = "WAITING FOR BACKGROUND"
        flag_color = warn
    else:
        flag_text = "PORTAL ACTIVE" if portal_active else "PORTAL IDLE"
        flag_color = accent if portal_active else (120, 120, 120)
    (fw, _), _ = cv2.getTextSize(flag_text, FONT, 0.6, 2)
    cv2.putText(frame, flag_text, (w - fw - 14, 30), FONT, 0.6, flag_color, 2)

    # --- Hands / pinch readout (top-left, below title bar) ---
    n_hands = len(hands_result["hands"]) if hands_result else 0
    cv2.putText(frame, f"hands detected: {n_hands}", (14, 70),
                FONT, 0.55, text_color, 1)

    if hands_result and hands_result["hands"]:
        # Show confidence for the most-pinched hand (lowest ratio = tightest pinch).
        best = min(hands_result["hands"], key=lambda hd: hd["ratio"])
        pinch_conf = max(0.0, min(1.0, 1.0 - (best["ratio"] / config.PINCH_OPEN_RATIO)))
        bar_text = f"pinch conf: {pinch_conf*100:5.1f}%"
        cv2.putText(frame, bar_text, (14, 96), FONT, 0.55, text_color, 1)

    # --- Portal progress bar (top-right area) ---
    bar_w, bar_h = 180, 14
    bar_x, bar_y = w - bar_w - 14, 60
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 1)
    fill_w = int(bar_w * np.clip(progress, 0, 1))
    if fill_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), accent, -1)
    pct_text = f"{progress*100:3.0f}%"
    cv2.putText(frame, pct_text, (bar_x, bar_y - 6), FONT, 0.45, text_color, 1)
    cv2.putText(frame, portal_state, (bar_x, bar_y + bar_h + 16), FONT, 0.45, text_color, 1)

    # --- Bottom status bar ---
    _translucent_rect(frame, (0, h - 34), (w, h), config.HUD_BG_COLOR, config.HUD_ALPHA)
    cv2.putText(frame, f"FPS {fps:05.1f}", (14, h - 10), FONT, 0.55, text_color, 1)

    status_bits = [f"drift: {drift_strategy}"]
    if not background_captured:
        status_bits.append("NO BACKGROUND — press 'b'")
    status_text = "   ".join(status_bits)
    color = warn if not background_captured else text_color
    (sw, _), _ = cv2.getTextSize(status_text, FONT, 0.5, 1)
    cv2.putText(frame, status_text, (w - sw - 14, h - 10), FONT, 0.5, color, 1)

    return frame
