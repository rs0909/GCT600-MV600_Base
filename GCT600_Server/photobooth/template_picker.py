"""Pick a target pose from a recorded movement (e.g. an expert's kick) and save it as a template.

    cd GCT600_Server
    python -m photobooth.template_picker --record      # record with the webcam, then pick
    python -m photobooth.template_picker clip.mp4      # pick from a video file

Uses the webcam like photobooth.app, so do not run both at the same time. Restart photobooth.app after
saving: it loads the templates when it starts.

Recording window:
    SPACE  start / stop recording (the picker opens on the new clip)      Q / ESC  quit

Picker window (the timeline under the frame: grey = limb speed, yellow marks = suggested frames where the
movement turns around, e.g. the top of a kick; green = similarity to the selected target's current template,
with the threshold line):
    <- / ->  or A / D   one frame        Up / Down or W / S   ten frames      SPACE  play / pause
    N / B    next / previous suggested frame
    1 .. 9   choose the target (config "targets")      TAB  next target
    ENTER    save this frame as the target's template (json + reference jpg; the old one goes to templates/backup)
    Q / ESC  quit
"""

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .app import load_config, load_templates, open_camera, parse_camera, server_path, PACKAGE_DIR, SERVER_DIR
from .ghost import draw_skeleton, photo_crop
from .shot import DetectedPerson, select_people
from .skeleton import MATCH_SEGMENTS, PoseTemplate, hidden_segments, pose_similarity, segment_directions

LOG = logging.getLogger("photobooth.picker")
WINDOW = "Template picker"
TIMELINE_H = 130
# cv2.waitKeyEx codes for the arrow keys (Windows, then Linux).
LEFT, UP, RIGHT, DOWN = (2424832, 65361), (2490368, 65362), (2555904, 65363), (2621440, 65364)
COLOURS = [(80, 220, 80), (240, 160, 60), (60, 160, 240), (200, 80, 200)]


# ---------------------------------------------------------------- motion analysis (no GUI; unit tested)

def angular_speed(prev, cur, dt, depth_weight=0.5, min_visibility=0.5):
    """Mean angle (rad/s) the matched limbs turned between two frames; NaN when no limb is seen in both."""
    pd, pv = segment_directions(prev.world, prev.visibility, depth_weight, min_visibility)
    cd, cv = segment_directions(cur.world, cur.visibility, depth_weight, min_visibility)
    both = pv & cv
    if dt <= 0 or not both.any():
        return float("nan")
    return float(np.arccos(np.clip(np.sum(pd[both] * cd[both], axis=1), -1.0, 1.0)).mean() / dt)


def smooth(values, window):
    """Moving average that skips NaNs (a frame stays NaN when its whole window is NaN)."""
    values = np.asarray(values, float)
    out = np.full(len(values), np.nan)
    half = max(0, int(window) // 2)
    for i in range(len(values)):
        part = values[max(0, i - half):i + half + 1]
        part = part[np.isfinite(part)]
        if part.size and np.isfinite(values[i]):
            out[i] = part.mean()
    return out


def motion_speed(frames, times, fps, smooth_seconds=0.1, **match_options):
    """Limb speed per frame (rad/s, smoothed): the mean over the people kept in both frames, NaN without people."""
    speed = np.full(len(frames), np.nan)
    for i in range(1, len(frames)):
        if frames[i] and len(frames[i]) == len(frames[i - 1]):
            v = [angular_speed(a, b, times[i] - times[i - 1], **match_options)
                 for a, b in zip(frames[i - 1], frames[i])]
            v = [x for x in v if np.isfinite(x)]
            if v:
                speed[i] = float(np.mean(v))
    return smooth(speed, max(1, round(smooth_seconds * fps)) | 1)


def suggest_frames(speed, fps, window_seconds=0.15, context_seconds=0.6, contrast=2.5, min_fraction=0.3,
                   min_gap_seconds=0.3):
    """Frames where the movement turns around: a speed minimum with fast motion both before and after it.

    That is where a kick, a punch or a swing reaches its end point and the body is clearest. Still parts of the
    clip (standing before the movement starts) have motion on one side only and are not suggested."""
    speed = np.asarray(speed, float)
    finite = np.isfinite(speed)
    if not finite.any():
        return []
    top = float(np.nanmax(speed))
    w = max(1, round(window_seconds * fps))
    c = max(1, round(context_seconds * fps))

    def side_max(part):
        part = part[np.isfinite(part)]
        return float(part.max()) if part.size else 0.0

    candidates = []
    for i in np.flatnonzero(finite):
        v = speed[i]
        if v > np.nanmin(speed[max(0, i - w):i + w + 1]):
            continue  # not the slowest frame around
        before, after = side_max(speed[max(0, i - c):i]), side_max(speed[i + 1:i + 1 + c])
        need = max(contrast * v, min_fraction * top)
        if before >= need and after >= need:
            candidates.append(int(i))
    gap = min_gap_seconds * fps
    picks = []
    for i in sorted(candidates, key=lambda i: speed[i]):  # the slowest frame of a turn wins
        if all(abs(i - j) >= gap for j in picks):
            picks.append(i)
    return sorted(picks)


def similarity_curve(template, frames, **match_options):
    """Similarity of each frame's first person to a one-person template (the booth's per-person score);
    NaN without people or template."""
    if template is None:
        return np.full(len(frames), np.nan)
    tp = template.people[0]
    return np.array([max(pose_similarity(tp, p.world, p.visibility, **match_options) for p in people)
                     if people else np.nan for people in frames])


def limb_problem(people, cfg):
    """Why these people make a poor template (too few limbs in view), or "" when they are fine."""
    hidden = [hidden_segments(p.world, p.visibility, cfg["match"]["min_visibility"]) for p in people]
    shown = min((len(MATCH_SEGMENTS) - len(h) for h in hidden), default=0)
    if shown >= int(cfg["min_template_limbs"]):
        return ""
    missing = sorted({label for h in hidden for label in h})
    return f"{shown}/{len(MATCH_SEGMENTS)} limbs seen, missing: {', '.join(missing)}. The whole body must be in view."


def save_template(templates_dir, target, people, frame_bgr, source):
    """Write target.json (+ the source clip and frame) and target.jpg; back up the previous pair first."""
    templates_dir = Path(templates_dir)
    json_path, jpg_path = templates_dir / f"{target}.json", templates_dir / f"{target}.jpg"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for path in (json_path, jpg_path):
        if path.exists():
            backup = templates_dir / "backup" / f"{path.stem}_{stamp}{path.suffix}"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
    PoseTemplate(target, [{"world": p.world, "visibility": p.visibility} for p in people]).save(json_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["source"] = source
    json_path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    cv2.imwrite(str(jpg_path), photo_crop(frame_bgr, people))
    return json_path


# ---------------------------------------------------------------- MediaPipe, recording, clip loading

def make_detector(num_poses):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(SERVER_DIR / "models/pose_landmarker_heavy.task")),
        num_poses=num_poses, output_segmentation_masks=False))


def detect(detector, frame_bgr, keep, num_poses):
    """The `keep` people nearest the camera, left to right (the same selection as photobooth.app)."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    found = [DetectedPerson.from_mediapipe(im, wl)
             for im, wl in zip(result.pose_landmarks or [], result.pose_world_landmarks or [])]
    return [found[i] for i in select_people(found, keep, w, h)]


def record(camera, out_dir, size=None):
    """Webcam preview; SPACE starts and stops recording. Returns the clip path, or None when quit first."""
    cap = open_camera(camera, size)
    if not cap.isOpened():
        LOG.error("Could not open camera %r (is photobooth.app or server_pose.py using it?)", camera)
        return None
    writer, path, stamps, started = None, None, [], 0.0
    try:
        while True:
            ok, frame = cap.read()
            now = time.time()
            if not ok:
                continue
            stamps = (stamps + [now])[-30:]
            view = frame.copy()
            if writer is not None:
                writer.write(frame)
                cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
                text = f"REC {now - started:4.1f} s   SPACE = stop and pick a frame"
            else:
                text = "SPACE = start recording   Q = quit"
            cv2.putText(view, text, (52, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return None  # a clip being recorded is kept, but not opened
            if key == ord(" "):
                if writer is None:
                    # The measured frame rate: webcams often deliver fewer frames than they report.
                    fps = (len(stamps) - 1) / max(1e-3, stamps[-1] - stamps[0]) if len(stamps) > 10 else 30.0
                    out_dir.mkdir(parents=True, exist_ok=True)
                    path = out_dir / f"expert_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), round(fps, 2), (w, h))
                    started = now
                    LOG.info("Recording %s at %.1f fps", path, fps)
                else:
                    writer.release()
                    writer = None
                    LOG.info("Saved %s", path)
                    return path
    finally:
        if writer is not None:
            writer.release()
        cap.release()


def load_clip(path, detector, keep, num_poses, show=True):
    """Every frame as JPEG bytes (a clip in memory would be too large raw) and the people in it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    images, frames, times = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        times.append(msec / 1000.0 if msec > 0 or not times else len(times) / fps)
        images.append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        frames.append(detect(detector, frame, keep, num_poses))
        if show:
            view = frame.copy()
            cv2.putText(view, f"Analysing {len(images)}/{total or '?'}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                raise SystemExit("Cancelled")
    cap.release()
    if not images:
        raise SystemExit(f"{path} has no frames")
    times = np.asarray(times, float)
    if len(times) > 1 and not np.all(np.diff(times) > 0):  # some containers report no timestamps
        times = np.arange(len(times)) / fps
    return images, frames, times, fps


# ---------------------------------------------------------------- picker window

def draw_timeline(width, index, speed, scores, suggestions, frames, threshold):
    strip = np.full((TIMELINE_H, width, 3), 30, np.uint8)
    n = len(frames)
    x = lambda i: int(round(i * (width - 1) / max(1, n - 1)))
    top, bottom = 18, TIMELINE_H - 8
    y = lambda v: int(round(bottom - v * (bottom - top)))
    for i, people in enumerate(frames):
        if not people:
            cv2.line(strip, (x(i), top), (x(i), bottom), (40, 40, 110), 1)
    peak = np.nanmax(speed) if np.isfinite(speed).any() else 0.0
    for values, colour in ((speed / peak if peak > 0 else speed, (170, 170, 170)), (scores, (80, 220, 80))):
        pts = [(x(i), y(min(1.0, max(0.0, v)))) for i, v in enumerate(values) if np.isfinite(v)]
        for a, b in zip(pts, pts[1:]):
            if b[0] - a[0] <= max(2, width // max(1, n) * 2):
                cv2.line(strip, a, b, colour, 1, cv2.LINE_AA)
    if np.isfinite(scores).any():
        ty = y(threshold)
        for sx in range(0, width, 12):
            cv2.line(strip, (sx, ty), (sx + 6, ty), (60, 140, 60), 1)
    for i in suggestions:
        cv2.drawMarker(strip, (x(i), 10), (0, 220, 255), cv2.MARKER_TRIANGLE_DOWN, 12, 2)
    cv2.line(strip, (x(index), 0), (x(index), TIMELINE_H), (255, 255, 255), 2)
    return strip


def picker(clip, images, frames, times, fps, cfg, templates_dir, keep):
    match = cfg["match"]
    match_options = {"depth_weight": match["depth_weight"], "min_visibility": match["min_visibility"]}
    targets = list(cfg["targets"])
    templates = load_templates(templates_dir, targets)
    speed = motion_speed(frames, times, fps, **match_options)
    suggestions = suggest_frames(speed, fps)
    LOG.info("%d frames, %.1f fps; suggested frames %s", len(images), fps, suggestions)
    target = 0
    scores = similarity_curve(templates.get(targets[target]), frames, **match_options)
    index, playing = (suggestions[0] if suggestions else 0), False
    message, message_until = "", 0.0

    state = {"index": index}
    cv2.namedWindow(WINDOW)
    cv2.createTrackbar("frame", WINDOW, index, max(1, len(images) - 1), lambda v: state.update(index=v))
    while True:
        index = int(np.clip(state["index"], 0, len(images) - 1))
        frame = cv2.imdecode(images[index], cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        view = frame.copy()
        for k, p in enumerate(frames[index]):
            draw_skeleton(view, p.image[:, :2] * (w, h), COLOURS[k % len(COLOURS)], 3)
        name = targets[target]
        score = scores[index]
        lines = [f"{Path(clip).name}  frame {index}/{len(images) - 1}  {times[index]:.2f} s"
                 f"{'  [suggested]' if index in suggestions else ''}",
                 f"target {target + 1}: {name}" + (f"   similarity to its template {score:.2f}"
                                                   if np.isfinite(score) else "   (no template yet)"),
                 "ENTER save   1-9/TAB target   A/D frame   W/S 10   N/B suggestion   SPACE play   Q quit"]
        if not frames[index]:
            lines[0] += "  NO PERSON"
        if time.time() < message_until:
            lines.append(message)
        for k, text in enumerate(lines):
            cv2.putText(view, text, (12, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(view, text, (12, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (80, 255, 255) if k == 3 else (255, 255, 255), 1, cv2.LINE_AA)
        timeline = draw_timeline(w, index, speed, scores, suggestions, frames, match["threshold"])
        cv2.imshow(WINDOW, np.vstack([view, timeline]))

        key = cv2.waitKeyEx(int(1000 / fps) if playing else 30)
        step = 0
        if key == -1:
            if playing:
                step = 1
                if index + 1 >= len(images):
                    playing = False
        elif key in (ord("q"), 27):
            break
        elif key == ord(" "):
            playing = not playing
        elif key in LEFT or key == ord("a"):
            step = -1
        elif key in RIGHT or key == ord("d"):
            step = 1
        elif key in UP or key == ord("w"):
            step = -10
        elif key in DOWN or key == ord("s"):
            step = 10
        elif key in (ord("n"), ord("b")):
            later = [i for i in suggestions if i > index] if key == ord("n") else \
                [i for i in reversed(suggestions) if i < index]
            if later:
                step = later[0] - index
            playing = False
        elif key == 9 or ord("1") <= key <= ord("9"):
            new = (target + 1) % len(targets) if key == 9 else key - ord("1")
            if new < len(targets):
                target = new
                scores = similarity_curve(templates.get(targets[target]), frames, **match_options)
        elif key in (13, 10):
            short = limb_problem(frames[index][:keep], cfg)
            if not frames[index]:
                message = "No person in this frame; nothing saved"
            elif short:
                message = f"NOT saved - {short}"
            else:
                source = {"clip": str(clip), "frame": index, "time": round(float(times[index]), 3)}
                path = save_template(templates_dir, name, frames[index][:keep], frame, source)
                templates[name] = PoseTemplate.load(path)
                scores = similarity_curve(templates[name], frames, **match_options)
                above = int(np.sum(scores >= match["threshold"]))
                message = (f"Saved {name} from frame {index}. {above} frames of this clip score >= "
                           f"{match['threshold']:g}. Restart photobooth.app to use it.")
                LOG.info("Saved %s (frame %d of %s)", path, index, clip)
            message_until = time.time() + 5
        if step:
            state["index"] = int(np.clip(index + step, 0, len(images) - 1))
            cv2.setTrackbarPos("frame", WINDOW, state["index"])
    cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", nargs="?", help="video file to pick from")
    parser.add_argument("--record", action="store_true", help="record a clip with the webcam first")
    parser.add_argument("--config", default=str(PACKAGE_DIR / "config.json"))
    parser.add_argument("--camera", help="webcam index for --record (overrides config)")
    parser.add_argument("--people", type=int, default=1, help="people in the template (expert: 1)")
    parser.add_argument("--recordings", default="photobooth/recordings", help="where --record saves clips")
    parser.add_argument("--save", type=int, metavar="FRAME", help="no window: save this frame and exit")
    parser.add_argument("--target", help="target name for --save")
    parser.add_argument("--list", action="store_true", help="no window: print the suggested frames and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    templates_dir = server_path(cfg["templates_dir"])
    clip = args.clip
    if args.record:
        clip = record(args.camera if args.camera is not None else cfg["camera"], server_path(args.recordings),
                      cfg.get("camera_size"))
        if clip is None:
            return 1
    if not clip:
        parser.error("give a clip or --record")

    num_poses = max(int(cfg["num_poses"]), args.people)
    detector = make_detector(num_poses)
    headless = args.list or args.save is not None
    images, frames, times, fps = load_clip(clip, detector, args.people, num_poses, show=not headless)
    if headless:
        match = cfg["match"]
        options = {"depth_weight": match["depth_weight"], "min_visibility": match["min_visibility"]}
        speed = motion_speed(frames, times, fps, **options)
        print(f"{len(images)} frames, {fps:.1f} fps, people found in {sum(1 for f in frames if f)}")
        print("suggested frames:", ", ".join(f"{i} ({times[i]:.2f} s)" for i in suggest_frames(speed, fps)) or "-")
        if args.save is not None:
            if not args.target or not 0 <= args.save < len(images) or not frames[args.save]:
                raise SystemExit("--save needs --target and a frame with a person in it")
            short = limb_problem(frames[args.save][:args.people], cfg)
            if short:
                raise SystemExit(f"Not saved: {short}")
            frame = cv2.imdecode(images[args.save], cv2.IMREAD_COLOR)
            source = {"clip": str(clip), "frame": args.save, "time": round(float(times[args.save]), 3)}
            print("saved", save_template(templates_dir, args.target, frames[args.save][:args.people], frame, source))
        return 0
    picker(clip, images, frames, times, fps, cfg, templates_dir, args.people)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
