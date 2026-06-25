"""
Phase 4 — Seamless Blending.

A hard-edge rectangle swap looks obviously fake. We build a soft mask
(binary box -> Gaussian blur -> use as alpha) and composite with it.
The mask strength is scaled by the portal's `progress` (from the Phase 3
state machine) so the effect grows/shrinks smoothly instead of snapping.

Also implements the roadmap's "cheap v1" occlusion fix: if a hand
passes in front of the open portal, redraw small disks around its
landmarks back on top of the patched frame, sourced from the live
frame, so the hand doesn't get erased along with the background.
"""
import numpy as np
import cv2

from . import config


def build_box_mask(frame_shape, box, blur_kernel=None, blur_sigma=None):
    """Binary box -> Gaussian-blurred soft mask, single channel, float32 in [0,1]."""
    h, w = frame_shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)

    if box is not None:
        x1, y1, x2, y2 = box
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1.0

    kernel = blur_kernel or config.MASK_BLUR_KERNEL
    sigma = blur_sigma if blur_sigma is not None else config.MASK_BLUR_SIGMA
    mask = cv2.GaussianBlur(mask, kernel, sigma)
    return mask


def composite(frame_bgr, background_ref, mask, progress=1.0):
    """frame = mask * background_ref + (1 - mask) * frame, scaled by progress.

    `progress` (0..1) comes from the Phase 3 state machine, letting the
    portal fade/grow in smoothly across TRANSITION_FRAMES instead of
    popping instantly between "off" and "on".
    """
    if background_ref is None:
        return frame_bgr

    effective_mask = mask * float(np.clip(progress, 0.0, 1.0))
    alpha = effective_mask[..., None]  # broadcast to 3 channels

    frame_f = frame_bgr.astype(np.float32)
    bg_f = background_ref.astype(np.float32)

    out = alpha * bg_f + (1.0 - alpha) * frame_f
    return np.clip(out, 0, 255).astype(np.uint8)


def protect_hands(composited_bgr, live_frame_bgr, hand_results, radius_px=None):
    """Redraw small disks around each hand landmark, sourced from the live
    (un-patched) frame, back onto the composited frame. Cheap v1 fix so a
    hand passing through the open portal doesn't get erased along with
    everything else.

    hand_results is the dict returned by PinchDetector.process().
    """
    if not hand_results or not hand_results.get("hands"):
        return composited_bgr

    radius = radius_px or config.HAND_PROTECT_RADIUS_PX
    h, w = composited_bgr.shape[:2]

    # Build one mask covering all landmark disks for all hands, then do a
    # single masked copy — cheaper than per-landmark slicing in a loop.
    protect_mask = np.zeros((h, w), dtype=np.uint8)
    for hand in hand_results["hands"]:
        landmarks = hand["landmarks"]
        for lm in landmarks.landmark:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(protect_mask, (cx, cy), radius, 255, -1)

    bool_mask = protect_mask.astype(bool)
    composited_bgr[bool_mask] = live_frame_bgr[bool_mask]
    return composited_bgr
