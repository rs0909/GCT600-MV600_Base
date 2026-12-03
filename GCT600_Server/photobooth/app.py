"""Photo booth main loop.

    cd GCT600_Server
    python -m photobooth.app                      # live booth
    python -m photobooth.app --camera clip.mp4    # a video file instead of the webcam

Owns the webcam (only one program can open it), so do NOT run server_pose.py at the same time.
Instead this program keeps server_pose's outputs alive for Unity: it imports server_pose and runs its
port 5050 socket and Flask threads, feeding them this loop's MediaPipe results. server_pose sends pose 0
only, which is the left-most of the people kept (see shot.select_people).

Keys in the preview window:
    R      after a countdown (template_countdown s), save the pose(s) as the current target's template
           (overwrites); R again during the countdown cancels it
    SPACE  take the current shot now          S  skip the current target
    N      new session (clears the photos in Unity)   Q / ESC  quit
"""

import argparse
import copy
import json
import logging
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .booth import Booth, Countdown
from .camera import CameraModel
from .ghost import GhostTracker, default_placement, draw_skeleton, ghost_points, make_card, photo_crop
from .clip import FrameBuffer
from .refiners import RESULT_VERSION, PlaceholderRefiner, RefinerSkipped, build_refiners
from .session_log import SessionRecorder
from .relay_link import HeadChannel, ResultPublisher
from .shot import DetectedPerson, Shot, position_ids, select_people
from .status import build_status
from .skeleton import MATCH_SEGMENTS, MP_BONES, IDX, PoseTemplate, hidden_segments

SERVER_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
LOG = logging.getLogger("photobooth")

DEFAULT_CONFIG = {
    "camera": 0,
    # Webcam capture size [w, h]; null = the driver's default. The HCAM01L opens at 640x480 by default, a 4:3 crop
    # of its 16:9 sensor (narrower view); 1280x720 shows the whole width at 30 fps. Recalibrate after changing it.
    "camera_size": [1280, 720],
    "people": 2,       # people in a photo: the ones nearest the camera
    "num_poses": 4,    # MediaPipe candidates, more than "people" so passers-by do not take a slot
    # MediaPipe pose model, models/pose_landmarker_<pose_model>.task: "heavy" (most accurate, ~120 ms per frame with a
    # person on the booth PC, so ~7 fps) or "full" (~50 ms, ~14 fps; 2D joints within a few pixels of heavy).
    "pose_model": "heavy",
    "targets": ["pose1", "pose2", "pose3", "pose4"],
    "templates_dir": "photobooth/templates",
    "output_dir": "photobooth/output",
    "camera_file": "photobooth/camera.json",
    # rule (one-person expert template): "each" = everyone is shot on their own when they match,
    # "all" = one shot when everyone matches, "any" = one shot when one person matches (see booth.py)
    # trigger: "peak" = shoot the best moment of a movement through the pose (enter / drop / settle_seconds),
    # "hold" = the pose must be held above the threshold for hold_seconds (see booth.py)
    "match": {"threshold": 0.9, "hold_seconds": 0.6, "depth_weight": 0.5, "min_visibility": 0.5, "rule": "each",
              "trigger": "peak", "enter": 0.75, "drop": 0.04, "settle_seconds": 0.4},
    "cooldown_seconds": 2.0,
    "template_countdown": 3.0,  # seconds between pressing R and saving the template
    "min_template_limbs": 6,    # R refuses a template showing fewer of the 10 matched limbs (body cut off)
    "ghost": True,              # draw the target pose over each person in the preview (and Unity's wall)
    "relay": {"host": "127.0.0.1", "port": 5060, "result_channel": "photo", "status_channel": "booth",
              "head_channels": {"A": "head-A", "B": "head-B"}},
    "status_rate": 15.0,  # live status messages per second for Unity's PhotoBoothGuide
    # Quest head samples (and camera frames) kept around each shot: EgoExoMoCap needs 3.2 s ending 0.3 s after it.
    "quest_window": {"before": 3.2, "after": 0.4},
    "refiners": ["placeholder", "egoexomocap"],
    "placeholder": {"default_depth": 2.5, "max_assoc_px": 250.0},
    # egoexo/server.py; label_slots: who wears which Quest when the camera pose is not calibrated
    # reselect: re-choose the shot frame from the EgoExoMoCap window (refiners.EgoExoMoCapRefiner.RESELECT_DEFAULTS);
    # looking further after the candidate needs a larger "after" here and in quest_window (the wait grows with it).
    "egoexomocap": {"url": "http://127.0.0.1:5070", "timeout": 60.0, "after": 0.3, "floor_y": 0.0,
                    "send_frames": True, "label_slots": {"P0": "A", "P1": "B"}, "reselect": {"enabled": False}},
    # Per-target trigger settings overriding "match" (booth.py: "peak", "hold", "still", "extreme"). Empty: as before.
    "per_target": {},
    # Session recording for offline comparison of capture strategies (session_log.py). Off by default.
    "record": {"enabled": False, "dir": "photobooth/recordings", "video": True},
    # Souvenir with QR link (souvenir.py: A/B picks from the Quests, avatar renders from Unity). Off by default.
    "souvenir": {"enabled": False},
    "serve_unity": True,
    # Extra pose port for more Unity clients (the Quest's first-person body); 5050 serves only one. 0 = off.
    "pose_fanout_port": 5055,
    # One pose port per Quest slot, each sending the person wearing that Quest (camera-matched, else label_slots):
    # the headset's own body and the other participant's. Empty: off (every headset reads pose 0 on 5055).
    "pose_slot_ports": {},
    # One Euro filter on the poses streamed to the Quests (smoothing.py): less jitter when still, no lag in fast
    # moves. min_cutoff (Hz) lower = smoother when still; beta higher = less lag when moving. Matching stays raw.
    "pose_smoothing": {"enabled": True, "min_cutoff": 1.2, "beta": 0.4},
    # The picture Unity gets at /snapshot: "mirrored" (camera + stick figures, flipped) or "preview" (annotated window).
    "unity_snapshot": "mirrored",
}


def merge(base, override):
    out = copy.deepcopy(base)
    for k, v in override.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    path = Path(path)
    if not path.exists():
        LOG.info("No %s; using defaults.", path)
        return copy.deepcopy(DEFAULT_CONFIG)
    return merge(DEFAULT_CONFIG, json.loads(path.read_text(encoding="utf-8")))


def server_path(p):
    p = Path(p)
    return p if p.is_absolute() else SERVER_DIR / p


def load_photos(directory, names):
    """Reference photos saved with the templates (name.jpg), where they exist."""
    photos = {}
    for name in names:
        path = directory / f"{name}.jpg"
        photo = cv2.imread(str(path)) if path.exists() else None
        if photo is not None:
            photos[name] = photo
    return photos


def load_templates(directory, names):
    templates = {}
    for name in names:
        path = directory / f"{name}.json"
        if path.exists():
            try:
                templates[name] = PoseTemplate.load(path)
            except (OSError, ValueError, KeyError) as exc:
                LOG.warning("Template %s is unreadable: %s", path, exc)
    return templates


class LoopTimer:
    """Where the main loop's time goes: every `every` seconds logs the frame rate and the mean milliseconds per
    stage, separately for frames with and without people (the booth slows down when someone is in view)."""

    def __init__(self, every=10.0):
        self.every = every
        self._start = self._mark = time.perf_counter()
        self._stats = {}  # people? -> [frames, {stage: seconds}]

    def frame_start(self):
        self._mark = time.perf_counter()

    def lap(self, stage):
        now = time.perf_counter()
        self._current[stage] = self._current.get(stage, 0.0) + now - self._mark
        self._mark = now

    def begin(self):
        self._current = {}
        self.frame_start()

    def end(self, with_people):
        entry = self._stats.setdefault(bool(with_people), [0, {}])
        entry[0] += 1
        for stage, sec in self._current.items():
            entry[1][stage] = entry[1].get(stage, 0.0) + sec
        now = time.perf_counter()
        if now - self._start < self.every:
            return
        for present, (n, stages) in sorted(self._stats.items()):
            total = sum(stages.values())
            parts = "  ".join(f"{k} {v / n * 1000:.0f}" for k, v in stages.items())
            LOG.info("Loop %s: %d frames, %.1f ms/frame (%.1f fps) - ms: %s", "people" if present else "empty",
                     n, total / n * 1000, n / total if total else 0.0, parts)
        self._stats = {}
        self._start = now


class ShotWorker(threading.Thread):
    """Waits for the Quest data (and camera frames) after the shot, saves the bundle, runs the refiners, publishes.

    Two threads: this one collects each shot on time and runs the fast refiners (placeholder); refiners marked
    `slow` (EgoExoMoCap, seconds per shot) run on a second thread, so a slow inference never makes the next
    shot's Quest window or frames fall out of their buffers."""

    def __init__(self, heads, refiners, publisher, window_before, window_after, frames=None, on_result=None):
        super().__init__(name="shot-worker", daemon=True)
        self.heads, self.publisher, self.frames = heads, publisher, frames
        self.on_result = on_result  # callback(shot, result) after each published result (session recording)
        self.fast = [r for r in refiners if not getattr(r, "slow", False)]
        self.slow = [r for r in refiners if getattr(r, "slow", False)]
        self.before, self.after = window_before, window_after
        self.jobs = queue.Queue()
        self.slow_jobs = queue.Queue()
        self._slow_thread = threading.Thread(target=self._run_slow, name="shot-refiner", daemon=True)

    def start(self):
        super().start()
        self._slow_thread.start()

    def submit(self, shot):
        self.jobs.put(shot)

    def close(self, timeout):
        self.jobs.put(None)
        self.join(timeout)
        self.slow_jobs.put(None)
        self._slow_thread.join(timeout)

    def run(self):
        while True:
            shot = self.jobs.get()
            if shot is None:
                return
            try:
                self._process(shot)
            except Exception:  # Keep the booth running whatever one shot does.
                LOG.exception("Shot %s/%d failed", shot.session, shot.index + 1)
                continue
            if self.slow:
                self.slow_jobs.put(shot)

    def _run_slow(self):
        while True:
            shot = self.slow_jobs.get()
            if shot is None:
                return
            try:
                for refiner in self.slow:
                    result = self._refine(shot, refiner)
                    selected = (result or {}).get("selected_time")
                    align = getattr(refiner, "reselect", {}).get("align_preview", False)
                    if selected is not None and align and abs(selected - shot.frame_time) > 1e-3:
                        self._realign(shot, selected)
            except Exception:
                LOG.exception("Shot %s/%d refinement failed", shot.session, shot.index + 1)
            shot.clip = None  # frees the frames

    def _process(self, shot):
        wait = shot.frame_time + self.after - time.time()
        if wait > 0:
            time.sleep(wait)
        for slot, channel in self.heads.items():
            samples, offset = channel.window(shot.frame_time - self.before, shot.frame_time + self.after)
            shot.quest[slot] = {"channel": channel.channel, "clock_offset": offset,
                                "samples": [s.to_dict(offset) for s in samples]}
        if self.frames is not None:
            shot.clip = self.frames.window(shot.frame_time - self.before, shot.frame_time + self.after)
        shot.save()
        LOG.info("Shot %d/%d saved to %s (Quest samples: %s, frames: %d)", shot.index + 1, shot.total,
                 shot.directory, {k: len(v["samples"]) for k, v in shot.quest.items()}, len(shot.clip or []))
        for refiner in self.fast:
            self._refine(shot, refiner)

    def _refine(self, shot, refiner):
        started = time.time()
        try:
            result = refiner.refine(shot)
        except (NotImplementedError, RefinerSkipped) as exc:
            LOG.warning("Shot %d/%d %s: %s", shot.index + 1, shot.total, refiner.name, exc)
            return None
        shot.save_result(result)
        if self.publisher is not None:
            self.publisher.send(result)
        LOG.info("Shot %d/%d %s result (%s, %d people) in %.2f s", shot.index + 1, shot.total, result["stage"],
                 refiner.name, len(result["people"]), time.time() - started)
        if self.on_result is not None:
            try:
                self.on_result(shot, result)
            except Exception:
                LOG.exception("on_result failed")
        return result

    def _realign(self, shot, selected_time):
        """The shot frame was re-chosen from the EgoExoMoCap window: move the photo and the MediaPipe result (A)
        to the camera frame nearest it, so A and B show the same moment. The first photo stays as
        image_candidate.png. One-person shots only (rule "each")."""
        import dataclasses
        import shutil
        from .clip import track
        if not shot.clip or len(shot.people) != 1:
            LOG.warning("Shot %d/%d: re-chosen frame not applied to the photo (%s)", shot.index + 1, shot.total,
                        "no camera frames" if not shot.clip else f"{len(shot.people)} people in the shot")
            return
        times = np.array([t for t, _, _ in shot.clip])
        j = int(np.argmin(np.abs(times - selected_time)))
        if abs(times[j] - selected_time) > 1.5 / 30.0:
            LOG.warning("Shot %d/%d: no camera frame near the re-chosen time (%.0f ms off; quest_window.after "
                        "shorter than egoexomocap.after?)", shot.index + 1, shot.total,
                        (times[j] - selected_time) * 1000)
            return
        person = track(shot.clip, shot.frame_time, shot.people[0])[j]
        if person is None:
            LOG.warning("Shot %d/%d: person lost at the re-chosen frame; photo kept", shot.index + 1, shot.total)
            return
        candidate = shot.directory / "image_candidate.png"
        if not candidate.exists() and (shot.directory / "image.png").exists():
            shutil.copyfile(shot.directory / "image.png", candidate)
        t, bgr, _ = shot.clip[j]
        moved = dataclasses.replace(
            shot, frame_rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), frame_time=float(t), people=[person], clip=None,
            notes=dict(shot.notes or {}, candidate_time=shot.frame_time, selected_time=float(t),
                       image_candidate="image_candidate.png"))
        moved.save()
        LOG.info("Shot %d/%d: photo and A moved %+.0f ms to the re-chosen frame", shot.index + 1, shot.total,
                 (t - shot.frame_time) * 1000)
        for refiner in self.fast:
            self._refine(moved, refiner)


class UnityBridge:
    """Runs server_pose.py's socket (5050) and Flask (5000) threads, fed from this loop."""

    def __init__(self, face_detector, fanout_port=0, slot_ports=None, demo_dir=None, smoothing=None,
                 render_dir=None):
        import sys
        if str(SERVER_DIR) not in sys.path:
            sys.path.insert(0, str(SERVER_DIR))
        import server_pose  # Imported here: it builds its Flask app and depth state on import.
        self.sp = server_pose
        if demo_dir is not None:
            self._serve_demos(server_pose.app, Path(demo_dir))
        if render_dir is not None:
            self._serve_renders(server_pose.app, Path(render_dir))
        threading.Thread(target=server_pose.socket_server_thread, name="unity-5050", daemon=True).start()
        self.slot_index = {}  # Quest slot -> index of its wearer in the result fed to server_pose
        if fanout_port or slot_ports:
            from .pose_fanout import PoseFanout
        if fanout_port:
            self.fanout = PoseFanout(server_pose, fanout_port, smoothing=smoothing)
        self.slot_fanouts = {slot: PoseFanout(server_pose, port, pick=lambda s=slot: self.slot_index.get(s),
                                              smoothing=smoothing)
                             for slot, port in (slot_ports or {}).items() if port}
        threading.Thread(target=lambda: server_pose.app.run(host="0.0.0.0", port=server_pose.WEB_PORT,
                                                             debug=False, use_reloader=False),
                         name="flask", daemon=True).start()
        threading.Thread(target=server_pose.face_detect_thread, args=(face_detector,), name="face",
                         daemon=True).start()

    @staticmethod
    def _serve_demos(app, directory):
        """GET /demo/<target>.mp4: the instructor's demonstration clip of a target (mocap_template.py), which the
        Quest's booth guide downloads and loops while that target is being shot."""
        from flask import abort, send_from_directory

        @app.route("/demo/<name>")
        def demo_clip(name):
            if not name.endswith(".mp4") or not (directory / name).is_file():
                abort(404)
            return send_from_directory(str(directory), name, mimetype="video/mp4", conditional=True)

    @staticmethod
    def _serve_renders(app, output_dir):
        """GET /render/<session>/shot<N>_<slot>_<A|B>.png: a shot's avatar renderings (the wall's SouvenirRenderer
        posts them to souvenir.py), for the headset's pick-your-shots (BoothSessionLink). Avatars only, no photos."""
        import re
        from flask import abort, send_from_directory
        session_ok = re.compile(r"^[0-9]{8}_[0-9]{6}$")
        name_ok = re.compile(r"^shot[0-9]{1,2}_[A-Za-z0-9-]{1,16}_[AB]\.png$")

        @app.route("/render/<session>/<name>")
        def render_image(session, name):
            directory = output_dir / session / "renders"
            if not session_ok.match(session) or not name_ok.match(name) or not (directory / name).is_file():
                abort(404)
            return send_from_directory(str(directory), name, mimetype="image/png", max_age=0)

    def feed(self, rgb, pose_result, annotated_bgr):
        sp = self.sp
        with sp.face_lock:
            sp.latest_rgb_frame = rgb
        with sp.lock:
            sp.current_landmarks_result = pose_result
            sp.current_face_result = sp.latest_face_result
            sp.current_frame = annotated_bgr


def _pt(p):
    return int(p[0]), int(p[1])


PERSON_COLORS = [(80, 220, 80), (60, 200, 255), (255, 160, 60), (200, 80, 255)]
GHOST_COLOR = (255, 240, 200)


def draw_target(frame_bgr, template, photo, people, ids, status, tracker, ghost=True):
    """The pose to strike: a ghost over each person still to be shot (or in the middle of an empty frame)
    and a reference card in the top-right corner."""
    if template is None or status.state == "done":
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    tracker.forget_except(ids)
    if ghost:
        placements = []  # (template person, anchor, scale)
        if len(template.people) == 1:
            for k, person in enumerate(people):
                if status.taken and k < len(status.taken) and status.taken[k]:
                    continue
                placed = tracker.place(ids[k], person, w, h)
                if placed is not None:
                    placements.append((template.people[0], *placed))
        elif status.matched:
            for t, k in enumerate(status.matched):
                placed = tracker.place(ids[k], people[k], w, h)
                if placed is not None:
                    placements.append((template.people[t], *placed))
        if not people:
            n = len(template.people)
            for t, tp in enumerate(template.people):
                (x, y), scale = default_placement(tp["world"], w, h)
                placements.append((tp, (x + (t - (n - 1) * 0.5) * w / (n + 1), y), scale))
        thickness = max(6, h // 50)
        for tp, anchor, scale in placements:
            draw_skeleton(frame_bgr, ghost_points(tp["world"], anchor, scale), GHOST_COLOR, thickness, alpha=0.45)

    size = h // 4
    card = make_card(template.people[0]["world"], photo, size)
    x0, y0 = w - size - 10, 40
    frame_bgr[y0:y0 + size, x0:x0 + size] = card
    cv2.rectangle(frame_bgr, (x0, y0), (x0 + size, y0 + size), GHOST_COLOR, 2)
    cv2.putText(frame_bgr, f"Do this: {status.target}", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(frame_bgr, f"Do this: {status.target}", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GHOST_COLOR, 1)
    return frame_bgr


def draw_skeletons(frame_bgr, people, matched=(), min_thick=1):
    """Each person's stick figure (no text, so the picture can be mirrored)."""
    h, w = frame_bgr.shape[:2]
    for k, person in enumerate(people):
        color = PERSON_COLORS[k % len(PERSON_COLORS)]
        thick = 3 if k in matched else min_thick
        pts = (person.image[:, :2] * (w, h)).astype(int)
        for a, b in MP_BONES:
            ia, ib = IDX[a], IDX[b]
            if min(person.visibility[ia], person.visibility[ib]) > 0.5:
                cv2.line(frame_bgr, _pt(pts[ia]), _pt(pts[ib]), color, thick)
    return frame_bgr


def draw(frame_bgr, people, ids, status, heads, publisher, flash, message, countdown=None):
    h, w = frame_bgr.shape[:2]
    matched = status.matched or []
    draw_skeletons(frame_bgr, people, matched)
    for k, person in enumerate(people):
        color = PERSON_COLORS[k % len(PERSON_COLORS)]
        pts = (person.image[:, :2] * (w, h)).astype(int)
        score = status.scores[k] if status.scores and k < len(status.scores) else None
        label = ids[k] if score is None else f"{ids[k]} {score:.2f}"
        if status.taken and k < len(status.taken) and status.taken[k]:
            label += " shot"
        cv2.putText(frame_bgr, label, _pt(pts[IDX["nose"]] + (0, -30)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if flash:
        frame_bgr[:] = cv2.addWeighted(frame_bgr, 0.3, np.full_like(frame_bgr, 255), 0.7, 0)

    lines = [f"Shot {min(status.shot_index + 1, status.total)}/{status.total}  target: {status.target or '-'}  "
             f"[{status.state}]  score {status.score:.2f}"]
    if status.state == "no-template":
        lines.append("No template for this target: strike the pose and press R")
    if status.state == "done":
        lines.append("Session complete. N = new session")
    quest = "  ".join(f"Quest {slot}: {'ok' if ch.latest() else '-'}" for slot, ch in heads.items())
    lines.append(f"{quest}  result: {publisher.status if publisher else 'off'}")
    if message:
        lines.append(message)
    for i, text in enumerate(lines):
        cv2.putText(frame_bgr, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame_bgr, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if status.hold > 0:
        cv2.rectangle(frame_bgr, (10, h - 30), (10 + int((w - 20) * status.hold), h - 12), (80, 220, 80), -1)
    if countdown is not None:  # seconds left before the template is saved
        text = str(int(np.ceil(countdown)))
        scale = h / 120
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        org = (w // 2 - tw // 2, h // 2 + th // 2)
        cv2.putText(frame_bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(scale * 6))
        cv2.putText(frame_bgr, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (60, 200, 255), int(scale * 3))
    return frame_bgr


def draw_qr_codes(frame_bgr, latest, size=150):
    """The souvenir QR codes (slot -> {"qr_png"}) in the bottom-left corner of the preview."""
    h = frame_bgr.shape[0]
    for k, (slot, item) in enumerate(sorted(latest.items())):
        qr = cv2.imdecode(np.frombuffer(item["qr_png"], np.uint8), cv2.IMREAD_COLOR)
        if qr is None:
            continue
        qr = cv2.resize(qr, (size, size), interpolation=cv2.INTER_NEAREST)
        x, y = 10 + k * (size + 10), h - size - 40
        if y < 0 or x + size > frame_bgr.shape[1]:
            continue
        frame_bgr[y:y + size, x:x + size] = qr
        cv2.putText(frame_bgr, f"Quest {slot}", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame_bgr


def independent_status(booth, status, booth_ids):
    """(per_person, slots) for build_status in independent sessions, else (None, None): each person's own target,
    template, scoring options and threshold, and every slot's progress (also of people out of view)."""
    if not booth.independent or status.targets is None:
        return None, None
    per_person = []
    for i, (target, shot) in enumerate(zip(status.targets, status.shot_indices)):
        per_person.append({"slot": booth_ids[i] if i < len(booth_ids) else f"P{i}", "target": target or "",
                           "shot": shot, "template": booth.templates.get(target) if target else None,
                           "options": booth.options_for(target) if target else booth.match_options,
                           "threshold": booth.threshold_for(target) if target else booth.threshold})
    slots = []
    for pid, done in sorted((status.progress or {}).items()):
        target = booth.targets[done] if done < booth.total else ""
        slots.append({"id": pid, "target": target, "shot": done, "done": done >= booth.total,
                      "template": booth.templates.get(target) if target else None})
    return per_person, slots


def slots_for_people(people, ids, heads, camera, width, height, label_slots, associate):
    """Quest slot -> index of the person wearing it: by projecting the Quest heads onto the people when the camera
    pose is calibrated; slots left over (no head data, too far apart) by label_slots (person id -> slot)."""
    out = {}
    if camera is not None and camera.pose_calibrated and people:
        latest = {}
        for slot, channel in heads.items():
            sample = channel.latest()
            if sample is not None:
                latest[slot] = np.asarray(sample.position, float)
        if latest:
            out = {slot: k for k, slot in associate(people, latest, camera, width, height).items()}
    taken = set(out.values())
    for k, pid in enumerate(ids):
        slot = label_slots.get(pid)
        if slot is not None and slot not in out and k not in taken:
            out[slot] = k
            taken.add(k)
    return out


def heads_for_people(people, ids, heads, camera, width, height, label_slots, associate):
    """The latest Quest head position (reference space) per person, or None: by projecting the heads onto the people
    when the camera pose is calibrated, otherwise by label_slots (person id -> Quest slot)."""
    latest = {}
    for slot, channel in heads.items():
        sample = channel.latest()
        if sample is not None:
            latest[slot] = np.asarray(sample.position, float)
    if not latest or not people:
        return [None] * len(people)
    if camera is not None and camera.pose_calibrated:
        pairs = associate(people, latest, camera, width, height)
        return [latest.get(pairs.get(k)) for k in range(len(people))]
    return [latest.get(label_slots.get(pid)) for pid in ids]


def parse_camera(value):
    return int(value) if str(value).isdigit() else str(value)


def open_camera(value, size=None):
    """cv2.VideoCapture of a webcam index, asked for `size` [w, h] (config "camera_size"), or of a video file."""
    source = parse_camera(value)
    cap = cv2.VideoCapture(source)
    if size and isinstance(source, int) and cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(size[0]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(size[1]))
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (int(size[0]), int(size[1])):
            LOG.warning("Camera %r gives %dx%d, not the configured %dx%d", value, got[0], got[1], size[0], size[1])
    return cap


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(PACKAGE_DIR / "config.json"))
    parser.add_argument("--camera", help="webcam index or video file (overrides config)")
    parser.add_argument("--no-window", action="store_true", help="no preview window (tests)")
    parser.add_argument("--no-unity", action="store_true", help="do not serve Unity on 5050/5000")
    parser.add_argument("--max-frames", type=int, default=0, help="stop after N frames (tests)")
    parser.add_argument("--shoot-at", type=int, nargs="*", default=[], help="frame numbers for manual shots (tests)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    if args.camera is not None:
        cfg["camera"] = args.camera
    templates_dir = server_path(cfg["templates_dir"])
    output_dir = server_path(cfg["output_dir"])
    match = cfg["match"]
    match_options = {"depth_weight": match["depth_weight"], "min_visibility": match["min_visibility"],
                     "yaw_invariant": bool(match.get("yaw_invariant", False))}

    pose_model = SERVER_DIR / f"models/pose_landmarker_{cfg['pose_model']}.task"
    if not pose_model.is_file():
        LOG.warning("%s not found (models/ is not in git; download it from https://storage.googleapis.com/"
                    "mediapipe-models/pose_landmarker/pose_landmarker_%s/float16/latest/pose_landmarker_%s.task). "
                    "Using the heavy model.", pose_model, cfg["pose_model"], cfg["pose_model"])
        pose_model = SERVER_DIR / "models/pose_landmarker_heavy.task"
    LOG.info("Pose model %s", pose_model.name)
    pose_detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model)),
        num_poses=max(int(cfg["num_poses"]), int(cfg["people"])), output_segmentation_masks=False))

    bridge = None
    if cfg["serve_unity"] and not args.no_unity:
        face_detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(SERVER_DIR / "models/face_landmarker.task")),
            output_face_blendshapes=False, output_facial_transformation_matrixes=True, num_faces=1))
        bridge = UnityBridge(face_detector, int(cfg.get("pose_fanout_port") or 0), cfg.get("pose_slot_ports") or {},
                             demo_dir=templates_dir, smoothing=cfg.get("pose_smoothing"), render_dir=output_dir)

    relay = cfg["relay"]
    heads = {slot: HeadChannel(relay["host"], relay["port"], ch).start() for slot, ch in relay["head_channels"].items()}
    publisher = ResultPublisher(relay["host"], relay["port"], relay["result_channel"]).start() \
        if relay.get("result_channel") else None
    status_publisher = ResultPublisher(relay["host"], relay["port"], relay["status_channel"]).start() \
        if relay.get("status_channel") else None
    souvenir = None
    if (cfg.get("souvenir") or {}).get("enabled"):
        from .souvenir import SouvenirService
        souvenir = SouvenirService(cfg["souvenir"], output_dir, relay, cfg["egoexomocap"].get("label_slots", {}),
                                   lambda channel: ResultPublisher(relay["host"], relay["port"], channel).start())
    # A new session from the wall display (Unity BoothSessionControl, key N there) on relay channel "booth-control":
    # {"command": "new_session", "id", "time"}; the same as N in this window. Stale or repeated requests are ignored
    # (the relay replays its newest message to a new subscriber).
    control_request = threading.Event()
    control_seen = set()

    def on_control(message):
        if not isinstance(message, dict) or message.get("command") != "new_session":
            return
        ident = message.get("id")
        if ident in control_seen or abs(time.time() - float(message.get("time", 0))) > 15.0:
            return
        control_seen.add(ident)
        LOG.info("New session requested by %s", message.get("from", "the relay"))
        control_request.set()

    control = None
    if relay.get("control_channel", "booth-control"):
        from .souvenir import JsonChannel
        control = JsonChannel(relay["host"], relay["port"], relay.get("control_channel", "booth-control"),
                              on_control).start()
    steps = None
    steps_cfg = cfg.get("headset_steps") or {}
    if cfg.get("independent_sessions") and steps_cfg.get("enabled"):
        from .headset_steps import DEFAULTS as STEP_DEFAULTS, HeadsetSteps
        steps_cfg = dict(STEP_DEFAULTS, **steps_cfg)
        steps = HeadsetSteps(relay["host"], relay["port"], steps_cfg["channels"], steps_cfg["stale_seconds"])
        LOG.info("Headset sessions on %s: a visitor is shot only at their headset's shot step (timeout %s s)",
                 ", ".join(steps_cfg["channels"].values()), cfg.get("shot_timeout"))
    window = cfg["quest_window"]
    frames = FrameBuffer(window["before"] + window["after"] + 3.0)  # + time for the peak decision to arrive
    recorder = None

    def on_result(shot, result):
        if recorder is not None:
            recorder.event("refine", shot=shot.index, labels=shot.labels, refiner=result.get("refiner"),
                           stage=result.get("stage"), frame_time=shot.frame_time,
                           candidate_time=result.get("candidate_time"), selected_time=result.get("selected_time"),
                           reselect=result.get("reselect"))

    worker = ShotWorker(heads, build_refiners(cfg["refiners"], cfg), publisher, window["before"], window["after"],
                        frames, on_result)
    worker.start()

    photos = load_photos(templates_dir, cfg["targets"])
    tracker = GhostTracker()
    booth = Booth(cfg["targets"], load_templates(templates_dir, cfg["targets"]), match["threshold"],
                  match["hold_seconds"], cfg["cooldown_seconds"], match_options, match.get("rule", "each"),
                  match.get("trigger", "peak"), match.get("enter", 0.75), match.get("drop", 0.04),
                  match.get("settle_seconds", 0.4), cfg.get("per_target") or None,
                  independent=bool(cfg.get("independent_sessions")), shot_timeout=cfg.get("shot_timeout"))
    # A Quest head per person only matters to "still" triggers that limit the head speed.
    use_heads = match.get("trigger") == "still" or \
        any(s.get("trigger") == "still" for s in (cfg.get("per_target") or {}).values())
    record = cfg.get("record") or {}
    head_associate = PlaceholderRefiner(max_assoc_px=cfg["placeholder"].get("max_assoc_px", 250.0))._associate

    def new_session():
        nonlocal recorder
        session = time.strftime("%Y%m%d_%H%M%S")
        booth.reset()
        if record.get("enabled"):
            if recorder is not None:
                recorder.close()
            recorder = SessionRecorder(server_path(record.get("dir", "photobooth/recordings")), session, cfg,
                                       record.get("video", True))
            if camera is not None:
                recorder.set_camera(camera.to_dict(), camera.width, camera.height)
            LOG.info("Recording session to %s", recorder.directory)
        if publisher is not None:  # An empty result with shot -1 tells Unity to clear the old photos.
            publisher.send({"version": RESULT_VERSION, "session": session, "shot": -1, "total": booth.total,
                            "stage": "session", "refiner": "", "target": "", "frame_time": time.time(),
                            "people": []})
        if souvenir is not None:
            souvenir.new_session(session, booth.total)
        LOG.info("Session %s: targets %s", session, booth.targets)
        return session

    cap = open_camera(cfg["camera"], cfg.get("camera_size"))
    if not cap.isOpened():
        LOG.error("Could not open camera %r (is server_pose.py or another program using it?)", cfg["camera"])
        return 1

    camera = None
    session = new_session()
    flash_until = 0.0
    message, message_until = "", 0.0
    template_timer = Countdown(float(cfg["template_countdown"]))
    next_status = 0.0
    frame_no = 0
    timer = LoopTimer(float(cfg.get("loop_log_seconds", 10.0)))
    try:
        while True:
            timer.begin()
            ok, frame_bgr = cap.read()
            timer.lap("read")
            now = time.time()
            if not ok:
                if isinstance(parse_camera(cfg["camera"]), str):
                    break  # end of the video file
                LOG.warning("Empty camera frame")
                continue
            frame_no += 1
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if camera is None:
                camera = CameraModel.load(server_path(cfg["camera_file"]), w, h)
                LOG.info("Camera %dx%d, intrinsics from %s, latency %.2f s", w, h, camera.source, camera.latency)
                if recorder is not None:
                    recorder.set_camera(camera.to_dict(), w, h)
            # When the frame was taken: Quest heads and the frame buffer are matched on this time.
            shown = now - camera.latency

            result = pose_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            timer.lap("pose")
            found = [DetectedPerson.from_mediapipe(im, wl)
                     for im, wl in zip(result.pose_landmarks or [], result.pose_world_landmarks or [])]
            kept = select_people(found, int(cfg["people"]), w, h)
            people = [found[i] for i in kept]
            ids = position_ids(people)
            frames.add(shown, frame_bgr, people)  # frame_bgr is only read from here on (previews draw on copies)
            # Same people and order for server_pose, which sends pose 0 to Unity.
            result = SimpleNamespace(pose_landmarks=[result.pose_landmarks[i] for i in kept],
                                     pose_world_landmarks=[result.pose_world_landmarks[i] for i in kept])

            timer.lap("people")
            key = -1
            if not args.no_window:
                key = cv2.waitKey(1) & 0xFF
            timer.lap("keys")
            manual = key == ord(" ") or frame_no in args.shoot_at
            if key in (ord("q"), 27):
                break
            if key == ord("n") or control_request.is_set():
                control_request.clear()
                session = new_session()
                template_timer.cancel()
            if key == ord("s"):
                booth.skip()
                template_timer.cancel()
            if key == ord("r") and booth.current_target:
                if template_timer.running:
                    template_timer.cancel()
                    message = "Template countdown cancelled"
                else:
                    template_timer.start(now)
                    message = f"Saving template '{booth.current_target}' in {template_timer.seconds:g} s (R = cancel)"
                message_until = now + template_timer.seconds
            if template_timer.due(now) and booth.current_target:
                flash_until = now + 0.2
                hidden = [hidden_segments(p.world, p.visibility, match["min_visibility"]) for p in people]
                seen = min((len(MATCH_SEGMENTS) - len(h) for h in hidden), default=0)
                missing = sorted({label for h in hidden for label in h})
                limbs = f"{seen}/{len(MATCH_SEGMENTS)} limbs seen" + (f", missing: {', '.join(missing)}" if missing else "")
                if not people:
                    message = "No person detected; template not saved"
                elif seen < int(cfg["min_template_limbs"]):
                    # Matching ignores limbs the template lacks: such a template would match almost any pose.
                    message = f"NOT saved - {limbs}. Step back so the whole body is in view."
                    LOG.warning("Template '%s' not saved: %s", booth.current_target, limbs)
                else:
                    target = booth.current_target
                    PoseTemplate(target, [{"world": p.world, "visibility": p.visibility} for p in people]) \
                        .save(templates_dir / f"{target}.json")
                    booth.templates[target] = PoseTemplate.load(templates_dir / f"{target}.json")
                    booth.rearm()  # the expert is still in the pose: no shot until they leave it
                    photos[target] = photo_crop(frame_bgr, people)
                    cv2.imwrite(str(templates_dir / f"{target}.jpg"), photos[target])
                    message = f"Saved template '{target}' with {len(people)} person(s) ({limbs})"
                    LOG.info("Saved template '%s' (%s)", target, limbs)
                    if recorder is not None:
                        recorder.event("template", shown, target=target)
                message_until = now + 5

            # No automatic shot while the template countdown runs: the old template could fire mid-pose.
            # The frame is kept by reference: a "peak" shot may be decided a few frames after its best frame.
            timer.lap("template")
            target_before = booth.current_target
            person_heads = heads_for_people(people, ids, heads, camera, w, h, cfg["egoexomocap"].get("label_slots", {}),
                                            head_associate) if use_heads else [None] * len(people)
            # Who is who: the Quest slot each person wears (camera-matched heads, else label_slots). Independent
            # sessions keep each slot's progress under that name, so people may swap places.
            slot_index = slots_for_people(people, ids, heads, camera, w, h, cfg["egoexomocap"].get("label_slots", {}),
                                          head_associate) if (booth.independent or (bridge and bridge.slot_fanouts)) else {}
            timer.lap("heads")
            if steps is not None:
                started = steps.apply(booth)
                if started and all(steps.idle(s) for s in steps.slots if s not in started):
                    LOG.info("New visitor at %s and nobody else in session: new booth session", ",".join(started))
                    session = new_session()
                    template_timer.cancel()
                    steps.apply(booth)  # reset() cleared the gates
            booth_ids = list(ids)
            if booth.independent:
                for slot_name, index in slot_index.items():
                    if index is not None and 0 <= index < len(booth_ids):
                        booth_ids[index] = slot_name
            status = booth.update(now, [] if template_timer.running else
                                  [(p.world, p.visibility, hd) for p, hd in zip(people, person_heads)],
                                  manual, booth_ids, (rgb, shown, people, ids))
            timer.lap("booth")
            if recorder is not None:
                recorder.frame(frame_no, shown, frame_bgr, people, ids, status.scores, status.target, status.state)
                recorder.heads(heads)
                if booth.current_target != target_before:
                    recorder.event("target", shown, target=booth.current_target, shot_index=booth.shot_index)
            if status.fire:
                flash_until = now + 0.2
                for capture in status.captures:
                    # Independent sessions: each capture has its own person's target and shot index.
                    cap_target = capture.target if capture.target is not None else status.target
                    cap_shot = capture.shot_index if capture.shot_index is not None else status.shot_index
                    target = f"manual:{cap_target}" if manual else cap_target
                    shot_dir = output_dir / session / f"shot_{cap_shot + 1}"
                    cap_rgb, cap_time, cap_people, cap_ids = capture.frame
                    if capture.indices is None:  # the whole frame
                        group, labels, directory = cap_people, cap_ids, shot_dir
                    else:  # one person; everyone's shots of this target share the photo slot
                        group = [cap_people[i] for i in capture.indices]
                        labels = [cap_ids[i] for i in capture.indices]
                        directory = shot_dir.with_name(f"{shot_dir.name}_{'_'.join(labels)}")
                    worker.submit(Shot(session, cap_shot, status.total, target, capture.score, cap_rgb,
                                       cap_time, group, capture.matched, camera=camera, labels=labels,
                                       directory=directory))
                    LOG.info("Click! shot %d/%d %s (%s, score %.2f, %.0f ms before the decision)",
                             cap_shot + 1, status.total, ",".join(labels) or "-", cap_target,
                             capture.score, (shown - cap_time) * 1000)
                    if recorder is not None:
                        recorder.event("shot", shown, target=cap_target, shot=cap_shot, labels=labels,
                                       score=capture.score, frame_time=cap_time, decided_time=shown, manual=manual,
                                       trigger=booth.trigger_for(cap_target))

            timer.lap("record+shots")
            if status_publisher is not None and now >= next_status:
                next_status = now + 1.0 / float(cfg["status_rate"])
                status_publisher.send(build_status(session, status, booth.templates.get(status.target), people,
                                                   booth.threshold_for(status.target), booth.rule,
                                                   booth.options_for(status.target),
                                                   template_timer.remaining(now), ids, booth.trigger,
                                                   *independent_status(booth, status, booth_ids)))

            timer.lap("status")
            preview = draw_target(frame_bgr.copy(), booth.templates.get(status.target), photos.get(status.target),
                                  people, ids, status, tracker, bool(cfg["ghost"]))
            annotated = draw(preview, people, ids, status, heads, publisher, now < flash_until,
                             message if now < message_until else "", template_timer.remaining(now))
            if souvenir is not None and souvenir.latest:
                draw_qr_codes(annotated, souvenir.latest)
            timer.lap("draw")
            if bridge is not None:
                if bridge.slot_fanouts:
                    bridge.slot_index = slot_index
                # /snapshot (the webcam video on the Quests' VR wall): "mirrored" = the camera picture with the
                # people's stick figures (no text), flipped, so wearers see themselves as in a mirror and no booth
                # text is shown backwards (the VR guide panel shows target and scores); "preview" = this window's
                # annotated picture as it is.
                if cfg.get("unity_snapshot", "mirrored") == "mirrored":
                    snapshot = cv2.flip(draw_skeletons(frame_bgr.copy(), people, status.matched or [], 2), 1)
                else:
                    snapshot = annotated
                bridge.feed(rgb, result, snapshot)
            timer.lap("unity")
            if not args.no_window:
                cv2.imshow("Photo booth", annotated)
            timer.lap("window")
            timer.end(people)
            if args.max_frames and frame_no >= args.max_frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        worker.close(timeout=cfg["quest_window"]["after"] + 30)
        if recorder is not None:
            recorder.close()
        if souvenir is not None:
            souvenir.close()
        time.sleep(0.5)  # let the publisher flush the last result
        for ch in heads.values():
            ch.stop()
        if steps is not None:
            steps.close()
        if control is not None:
            control.stop()
        for p in (publisher, status_publisher):
            if p is not None:
                p.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
