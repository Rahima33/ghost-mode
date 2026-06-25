"""
Ghost Mode — central configuration.

Every tunable constant lives here so you can tweak behavior without
hunting through the pipeline code. Grouped to mirror the roadmap phases.
"""

# ---------------------------------------------------------------------------
# Phase 0 — Camera / window
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Ghost Mode"

# Try to lock auto-exposure. This is camera/driver dependent — on Linux with
# V4L2 backend, 0.25 = manual, 0.75 = auto (yes, it's backwards-looking, but
# that's the OpenCV/V4L2 convention). On some webcams this property is
# ignored entirely. See Phase 1 notes in README.
TRY_LOCK_EXPOSURE = True
CAP_AUTO_EXPOSURE_MANUAL_VALUE = 0.25
MANUAL_EXPOSURE_VALUE = -6  # only used if backend supports CAP_PROP_EXPOSURE

# ---------------------------------------------------------------------------
# Phase 1 — Static patch / hardcoded box (used only by run_phase1_static.py)
# ---------------------------------------------------------------------------
STATIC_BOX = (200, 150, 500, 450)  # (x1, y1, x2, y2)

# ---------------------------------------------------------------------------
# Pre-background waiting guide
# ---------------------------------------------------------------------------
# Small centered box shown before the first background capture. It is only a
# visual guide and does not affect compositing or tracking.
WAITING_BOX_W = 240
WAITING_BOX_H = 160
WAITING_BORDER_COLOR = (180, 180, 180)
WAITING_BORDER_THICKNESS = 2

# ---------------------------------------------------------------------------
# Phase 2 — Hand tracking & pinch gesture
# ---------------------------------------------------------------------------
MAX_NUM_HANDS = 2
HAND_DETECTION_CONFIDENCE = 0.5
HAND_TRACKING_CONFIDENCE = 0.5

# Landmark indices (MediaPipe Hands)
LM_WRIST = 0
LM_THUMB_CMC = 1
LM_THUMB_MCP = 2
LM_THUMB_IP = 3
LM_THUMB_TIP = 4
LM_INDEX_MCP = 5
LM_INDEX_PIP = 6
LM_INDEX_DIP = 7
LM_INDEX_TIP = 8
LM_MIDDLE_MCP = 9
LM_MIDDLE_PIP = 10
LM_MIDDLE_DIP = 11
LM_MIDDLE_TIP = 12
LM_RING_MCP = 13
LM_RING_PIP = 14
LM_RING_DIP = 15
LM_RING_TIP = 16
LM_PINKY_MCP = 17
LM_PINKY_PIP = 18
LM_PINKY_DIP = 19
LM_PINKY_TIP = 20

# Pinch distance is normalized by wrist->middle_mcp distance (a stable
# "palm size" reference) so the threshold doesn't depend on hand distance
# from the camera. These thresholds are on that *normalized* ratio.
PINCH_CLOSE_RATIO = 0.40   # ratio below this => pinch is considered "closed/active"
PINCH_OPEN_RATIO = 0.50    # ratio above this => pinch is considered "released"
# Hysteresis gap (OPEN_RATIO > CLOSE_RATIO) prevents flicker right at the
# boundary — this is the "different thresholds for started vs released"
# from the roadmap.

DRAW_HAND_LANDMARKS = True
OPEN_PALM_MIN_EXTENDED_FINGERS = 3
OPEN_PALM_EXTENSION_RATIO = 1.05

# ---------------------------------------------------------------------------
# Phase 3 — Dynamic portal position / state machine
# ---------------------------------------------------------------------------
FACE_DETECTION_CONFIDENCE = 0.6
# Portal box is derived from the face bounding box, scaled up around the
# face center so it covers head+shoulders rather than just the face crop.
PORTAL_SCALE_W = 2.6
PORTAL_SCALE_H = 3.2
PORTAL_VERTICAL_SHIFT = 0.15  # shift box down a bit (fraction of box height)

# Fallback box if no face is detected (keeps the portal from disappearing
# for a few frames e.g. if the person turns their head)
FACE_LOST_GRACE_FRAMES = 15

# State machine animation speed (frames to go fully CLOSED <-> OPEN)
TRANSITION_FRAMES = 10  # ~0.33s at 30fps

# ---------------------------------------------------------------------------
# Two-hand stretch gesture (custom feature)
# ---------------------------------------------------------------------------
# When BOTH hands are pinching simultaneously, each hand's pinch point
# (thumb-index midpoint) becomes a corner of the portal, and the box is
# redrawn live between them every frame instead of following the face.
# Releasing both pinches locks the portal open at its last stretched size.
# To close a locked portal, hold an open palm (no pinch) with at least one
# tracked hand for STRETCH_CLOSE_HOLD_FRAMES consecutive frames.
STRETCH_MIN_BOX_PX = 40
STRETCH_CLOSE_HOLD_FRAMES = 24

# ---------------------------------------------------------------------------
# Phase 4 — Seamless blending
# ---------------------------------------------------------------------------
MASK_BLUR_KERNEL = (21, 21)   # smaller edge softening to reduce live-frame leakage
MASK_BLUR_SIGMA = 0

# Cheap v1 occlusion fix: redraw a dilated region around hand landmarks back
# on top of the patched frame so a hand passing through the portal doesn't
# get erased.
HAND_OCCLUSION_PROTECT = True
HAND_PROTECT_RADIUS_PX = 28  # radius around each landmark redrawn from live frame

# Portal outline so the cloak has a visible boundary like the reference clip.
PORTAL_BORDER_COLOR = (0, 220, 255)
PORTAL_BORDER_THICKNESS = 3

# ---------------------------------------------------------------------------
# Phase 5 — Background drift robustness
# ---------------------------------------------------------------------------
# Strategy switch: "exposure_lock" | "running_average" | "periodic_recapture" | "off"
DRIFT_STRATEGY = "running_average"

# running_average: background_ref slowly blends toward the live frame, but
# ONLY outside the current portal box, so we never contaminate the
# reference with the person's own pixels.
RUNNING_AVERAGE_ALPHA = 0.005  # smaller => even slower drift adaptation

# periodic_recapture: re-grab background_ref automatically whenever the
# portal has been fully CLOSED for N consecutive frames AND no person-shaped
# motion is detected in front of the camera (simple frame-diff heuristic).
RECAPTURE_WHEN_CLOSED_FRAMES = 60       # ~2s closed before considering recapture
RECAPTURE_MOTION_THRESHOLD = 18.0       # mean abs diff below this == "scene is empty"
RECAPTURE_COOLDOWN_FRAMES = 150         # don't recapture more than once per ~5s

# ---------------------------------------------------------------------------
# Phase 6 — HUD / polish
# ---------------------------------------------------------------------------
HUD_FONT = "FONT_HERSHEY_SIMPLEX"
HUD_ACCENT_COLOR = (60, 220, 130)     # BGR — terminal-green accent
HUD_BG_COLOR = (18, 18, 18)
HUD_TEXT_COLOR = (230, 230, 230)
HUD_WARN_COLOR = (50, 50, 230)
HUD_ALPHA = 0.55                       # translucency of HUD panels

# ---------------------------------------------------------------------------
# Phase 7 — Stretch: selfie segmentation instead of box
# ---------------------------------------------------------------------------
USE_SEGMENTATION = False  # toggle at runtime with the 's' key too
SEGMENTATION_MODEL_SELECTION = 1  # 0 = general, 1 = landscape (faster)
SEGMENTATION_THRESHOLD = 0.6
SEGMENTATION_MASK_BLUR_KERNEL = (21, 21)
