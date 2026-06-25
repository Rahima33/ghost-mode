"""
Phase 7 — Stretch: selfie segmentation instead of a rectangle.

Swaps the box mask for mediapipe.solutions.selfie_segmentation, so the
"invisible" region follows the actual silhouette instead of a box. This
is the closer-to-real "invisibility cloak" version. Toggle at runtime
with the 's' key, or set config.USE_SEGMENTATION = True to start in
this mode.
"""
import cv2
import numpy as np
import mediapipe as mp

from . import config


class SegmentationMask:
    def __init__(self, model_selection=None):
        self._mp_seg = mp.solutions.selfie_segmentation
        self.segmenter = self._mp_seg.SelfieSegmentation(
            model_selection=model_selection
            if model_selection is not None
            else config.SEGMENTATION_MODEL_SELECTION
        )

    def close(self):
        self.segmenter.close()

    def get_mask(self, frame_bgr, portal_box=None):
        """Returns a float32 [0,1] single-channel soft mask of the
        detected person silhouette, optionally restricted to within
        `portal_box` (so the cloak only affects the person where they
        overlap the portal region, consistent with the box-based modes).
        """
        h, w = frame_bgr.shape[:2]
        rgb = frame_bgr[:, :, ::-1]
        results = self.segmenter.process(rgb)

        if results.segmentation_mask is None:
            return np.zeros((h, w), dtype=np.float32)

        raw_mask = results.segmentation_mask  # float32, values ~[0,1]
        binary = (raw_mask > config.SEGMENTATION_THRESHOLD).astype(np.float32)

        if portal_box is not None:
            x1, y1, x2, y2 = portal_box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            box_mask = np.zeros((h, w), dtype=np.float32)
            if x2 > x1 and y2 > y1:
                box_mask[y1:y2, x1:x2] = 1.0
            binary = binary * box_mask

        soft = cv2.GaussianBlur(binary, config.SEGMENTATION_MASK_BLUR_KERNEL, 0)
        return soft
