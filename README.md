# Ghost Mode

A real-time "invisibility cloak" built with OpenCV + MediaPipe. Pinch your
thumb and index finger together to open a portal centered on your face;
everything inside it is replaced with a clean background captured earlier,
so you appear to vanish there. Release the pinch to close it.

## How it works (the whole trick)

Capture a clean background frame once. Each frame, copy the pixels inside a
"portal" box from that stored background over the live frame in the same
spot. A pinch gesture from MediaPipe Hands toggles whether that copy
happens. Everything else in this project is making that *look good* and
*not break* when lighting, motion, or hands get involved.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Important — MediaPipe version is pinned on purpose.** Recent `mediapipe`
releases (0.10.2x+) removed the legacy `mp.solutions` API (`Hands`,
`FaceDetection`, `SelfieSegmentation`) in favor of a new Task API that
needs separately downloaded `.task` model files. This project uses the
legacy `solutions` API — it's simpler, matches almost every MediaPipe
tutorial you'll find, and `requirements.txt` pins `mediapipe==0.10.14`,
which still ships it. Don't `pip install --upgrade mediapipe` or you'll
break the imports in `hand_tracking.py` / `face_tracking.py` /
`segmentation.py`.

## Running it

```bash
# Phase 1 — prove the core illusion with a hardcoded box, no gestures
python -m ghost_mode.run_phase1_static

# Phase 2 — hand tracking + pinch detection only, prints PINCH to console
python -m ghost_mode.hand_tracking

# Full pipeline (all phases wired together)
python -m ghost_mode.main
```

Optional flags on the full pipeline:

```bash
python -m ghost_mode.main --camera 1          # different camera index
python -m ghost_mode.main --segmentation      # start in Phase 7 segmentation mode
python -m ghost_mode.main --no-hud            # disable the HUD overlay
```

### Controls (full pipeline)

| Key | Action |
|---|---|
| `b` | (Re)capture the background reference — step out of frame first |
| `s` | Toggle box-mask mode vs. selfie-segmentation mode (Phase 7) |
| `d` | Cycle background-drift strategy (Phase 5) |
| `q` / `Esc` | Quit |

**First thing to do every run:** step out of frame and press `b` to
capture the background before pinching — there's nothing to reveal until
you do.

## Project structure

```
ghost_mode/
  config.py              All tunable constants, grouped by phase
  camera.py               Phase 0 — webcam open, mirror, FPS counter, exposure lock
  run_phase1_static.py     Phase 1 — standalone static-box patch test
  hand_tracking.py         Phase 2 — PinchDetector (MediaPipe Hands + hysteresis)
  face_tracking.py         Phase 3 — FaceAnchor (portal box) + PortalState (state machine)
  compositing.py           Phase 4 — soft mask blending + hand-occlusion protection
  background_manager.py    Phase 5 — drift strategies (running avg / periodic recapture / exposure lock)
  hud.py                   Phase 6 — terminal-style overlay
  segmentation.py          Phase 7 — selfie-segmentation silhouette mode
  main.py                  Wires every phase into the full pipeline
test_smoke.py              Synthetic-frame test exercising the whole pipeline (no camera needed)
requirements.txt
```

Each phase module is independently runnable/testable, matching the
roadmap's own advice: get Phase 1 looking right with zero gesture logic
first, so when something looks wrong later you know whether to look at the
patch logic or the gesture detection.

## Tuning

Almost everything you'd want to adjust lives in `config.py`, grouped by
phase: pinch thresholds, portal box scale, transition speed, mask blur,
drift strategy and its parameters, HUD colors, segmentation settings.

### Pinch not registering / too sensitive
Adjust `PINCH_CLOSE_RATIO` / `PINCH_OPEN_RATIO` in `config.py`. Lower
values require a tighter pinch. Keep `PINCH_OPEN_RATIO > PINCH_CLOSE_RATIO`
— that gap is the hysteresis band that stops the portal flickering open/
closed right at the threshold.

### Portal box position/size feels off
`PORTAL_SCALE_W`, `PORTAL_SCALE_H`, `PORTAL_VERTICAL_SHIFT` control how the
box is scaled and shifted relative to the detected face box.

### Background patch becomes a visible rectangle after a minute
This is the auto-exposure/white-balance drift problem called out in the
roadmap's Phase 1 — the live feed keeps adjusting while your stored
`background_ref` doesn't. Press `d` to cycle to `running_average` or
`periodic_recapture` drift strategy, or just press `b` to recapture
manually. `exposure_lock` is attempted automatically at startup but is
genuinely camera/driver dependent — some UVC webcams ignore the OpenCV
property calls entirely, so don't rely on it alone.

### Hand disappears when passing through an open portal
This is handled by `protect_hands()` in `compositing.py` (redraws a small
disk from the live frame around each hand landmark, on top of the
patched result) — it's a cheap v1 fix as noted in the roadmap, not
pixel-perfect silhouette tracking. For the real fix, use Phase 7
segmentation mode (`s` key or `--segmentation`), which follows your
actual silhouette instead of a box, so a hand in front of your own body
doesn't get treated as "inside the portal" in the first place.

## Honest note on where the difficulty actually sits

The MediaPipe Hands/Face integration is mostly calling an existing
solution — low depth, fast to get working. The real engineering, worth
being deliberate about, is Phases 4–5: a real-time compositing pipeline
that doesn't visibly degrade over a session due to lighting drift or
occlusion. That's video-engineering work, not ML work — good to know if
you're weighing time spent here against a deeper-learning-skill project.

## Testing without a webcam

`test_smoke.py` runs the entire pipeline (hand tracking, face tracking,
state machine, compositing, all three drift strategies, segmentation,
HUD) against generated synthetic frames. It won't tell you if the
*illusion* looks good — you need a real camera and real lighting for
that — but it does prove the code runs end-to-end without crashing:

```bash
python test_smoke.py
```
