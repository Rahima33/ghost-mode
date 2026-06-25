
```markdown
# Ghost Mode

A real-time "invisibility cloak" built with OpenCV + MediaPipe. Capture a
clean background, pinch with one hand to open a portal anchored on your
face, or pinch with both hands to stretch a custom portal between them.
Whatever's inside the portal is replaced with your captured background, so
you appear to vanish there.

## How it works (the whole trick)

Capture a clean background frame once, along with the specific patch of it
under your default portal box. Each frame, that captured patch is resized
to fit the current portal box and painted over the live frame in that
spot — so resizing or moving the portal never reveals background pixels
that weren't part of your original capture. A pinch gesture from MediaPipe
Hands controls whether that copy happens and how big the portal is.
Everything else in this project is making that *look good* and *not break*
when lighting, motion, or hands get involved.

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

# Full pipeline
python -m ghost_mode.main
```

Optional flags on the full pipeline:

```bash
python -m ghost_mode.main --camera 1          # different camera index
python -m ghost_mode.main --segmentation      # start in silhouette mode
python -m ghost_mode.main --no-hud            # disable the HUD overlay
```

### How the gestures work

When you launch the full pipeline, you start in **WAITING FOR BACKGROUND**
mode: a small box sits centered on screen, hand/face tracking are running
underneath but don't control anything yet.

1. Step out of frame so the box is over empty background.
2. Press `b`. This captures the background *and* the exact patch under
   that box, and switches the app into active mode.
3. Step back in. **Single-hand pinch** opens/closes the portal at that
   captured box's position (it doesn't follow your face anymore — it
   stays where you captured it).
4. **Two-hand pinch**: each hand's pinch point becomes a corner of the
   portal, and the box stretches live between your hands as you move
   them. The captured patch is resized to fill whatever size you stretch
   it to — you'll never see pixels from outside the original capture.
5. Release both hands and the portal **locks open** at that stretched
   size — it doesn't snap shut.
6. To close a locked/stretched portal, hold an **open palm** (no pinch,
   fingers extended) for about a second.

### Controls (full pipeline)

| Key | Action |
|---|---|
| `b` | (Re)capture the background reference and patch — step out of frame first |
| `r` | Reset to WAITING FOR BACKGROUND and clear the captured reference |
| `s` | Toggle box-mask mode vs. selfie-segmentation mode |
| `d` | Cycle background-drift strategy |
| `q` / `Esc` | Quit |

## Project structure

```
ghost_mode/
  config.py              All tunable constants, grouped by phase
  camera.py               Webcam open, mirror, FPS counter, exposure lock
  run_phase1_static.py     Standalone static-box patch test, no gestures
  hand_tracking.py         PinchDetector: pinch + open-palm detection,
                            stable Left/Right handedness, per-hand pinch point
  face_tracking.py         PortalState (open/close animation state machine)
                            + StretchState (two-hand stretch / lock / open-palm close)
  compositing.py           Soft mask blending + hand-occlusion protection
  background_manager.py    selected_box capture + render_for_box patch
                            resizing, plus drift strategies (running avg /
                            periodic recapture / exposure lock)
  hud.py                   Terminal-style overlay, including WAITING/LOCKED/
                            STRETCHING state labels
  segmentation.py          Selfie-segmentation silhouette mode
  main.py                  Wires everything into the full pipeline, including
                            the WAITING FOR BACKGROUND gate
test_smoke.py              Synthetic-frame tests for the whole pipeline,
                            including stretch-gesture and background-patch
                            ROI tests (no camera needed)
requirements.txt
```

## Tuning

Almost everything lives in `config.py`, grouped by section: pinch
thresholds, open-palm extended-finger thresholds, portal box size, the
waiting-box size, two-hand stretch minimum size and close-hold duration,
mask blur, drift strategy and its parameters, HUD colors, segmentation
settings.

### Pinch not registering / too sensitive
Adjust `PINCH_CLOSE_RATIO` / `PINCH_OPEN_RATIO`. Lower values require a
tighter pinch. Keep `PINCH_OPEN_RATIO > PINCH_CLOSE_RATIO` — that gap is
the hysteresis band that stops the portal flickering open/closed right at
the threshold.

### Open palm not closing a locked/stretched portal
Check `OPEN_PALM_MIN_EXTENDED_FINGERS` and `OPEN_PALM_EXTENSION_RATIO` — a
hand only counts as an "open palm" once enough fingers are extended past
that ratio. `STRETCH_CLOSE_HOLD_FRAMES` controls how long you need to hold
it.

### Cloak shows pixels that weren't part of your background capture
This was a real bug, now fixed: `background_manager.py`'s `selected_box`
and `render_for_box` make sure only the patch you actually captured at `b`
time is ever shown, resized to fit the current portal box — never new
pixels read from elsewhere in the original frame.

### Background patch becomes a visible rectangle after a minute
This is the auto-exposure/white-balance drift problem — the live feed
keeps adjusting while your stored background doesn't. Press `d` to cycle
to `running_average` or `periodic_recapture`, or press `b` to recapture
manually. `exposure_lock` is attempted automatically at startup but is
genuinely camera/driver dependent.

### Hand disappears when passing through an open portal
Handled by `protect_hands()` in `compositing.py` — a cheap fix, not
pixel-perfect. For the real fix, use segmentation mode (`s` key or
`--segmentation`), which follows your actual silhouette instead of a box.

## Testing without a webcam

```bash
python test_smoke.py
```

Runs the full pipeline against synthetic frames, plus dedicated tests for
the open-palm/extended-finger detector, the two-hand stretch/lock state
machine, and the background patch ROI logic (confirming stretched regions
never leak pixels from outside the captured patch). Won't tell you if the
illusion *looks* good — that needs a real camera — but proves nothing
crashes or misbehaves logically.
```
