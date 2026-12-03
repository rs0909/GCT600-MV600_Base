"""Session recording: the raw booth input of a session, so capture strategies can be replayed and compared offline.

Turned on with config "record": {"enabled": true}. Off (the default), nothing here runs.
One folder per booth session (N starts a new one), under "record.dir" (default photobooth/recordings, gitignored:
the video shows people's faces; keep recordings off shared drives).

    <dir>/<session>/
        meta.json      {"format": 1, "session", "started", "config", "camera" (CameraModel dict or null),
                        "image_size": [w, h] or null, "video": "video.mp4" or null}
        video.mp4      the webcam frames as read (BGR, mp4v), one video frame per frames.jsonl line
        frames.jsonl   one line per frame, in video order:
                       {"i": video frame index, "frame_no": the app's frame counter, "time": PC time the frame was
                        taken (camera latency removed, the clock Quest heads and shots use),
                        "target", "state", "ids": ["P0", ...],
                        "scores": per person (null: not compared),
                        "people": [{"image": 33x3, "world": 33x3, "visibility": 33}]}
        heads.jsonl    one line per Quest head sample: {"slot", "pc_time", "quest_time", "quest_time_on_pc",
                       "sequence", "position", "rotation"} (relay_link.HeadSample.to_dict plus the slot)
        events.jsonl   {"type", "time", ...}:
                       "target"   the booth moved to a new target ("target", "shot_index")
                       "shot"     a shot was decided ("target", "labels", "score", "frame_time": the shot frame's
                                  time, "decided_time", "manual")
                       "template" a template was saved ("target")
                       "refine"   a refiner result ("shot", "labels", "refiner", "candidate_time", "selected_time")

Writing runs on its own thread; the booth loop only queues. If the disk falls behind, frames are dropped
(frames.jsonl and the video stay in step; "dropped" in the closing log says how many).

load_session(path) reads a recording back (see RecordedSession).
"""

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
LOG = logging.getLogger("photobooth.record")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def _line(record):
    return json.dumps(record, default=_json_default, separators=(",", ":")) + "\n"


class SessionRecorder:
    """Records one session folder. All public methods are cheap and safe to call from the booth loop."""

    def __init__(self, root, session, config=None, video=True, fps=30.0, max_queue=240):
        self.directory = Path(root) / session
        self.directory.mkdir(parents=True, exist_ok=True)
        self.session, self.video, self.fps = session, bool(video), float(fps)
        self.meta = {"format": FORMAT_VERSION, "session": session, "started": time.time(), "config": config,
                     "camera": None, "image_size": None, "video": "video.mp4" if self.video else None}
        self._write_meta()
        self._queue = queue.Queue(maxsize=max_queue)
        self._head_after = {}  # slot -> pc_time of the last head sample written
        self.frames_written = 0
        self.dropped = 0
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=f"record-{session}", daemon=True)
        self._thread.start()

    # ---- booth loop side ----

    def set_camera(self, camera_dict, width, height):
        self.meta["camera"], self.meta["image_size"] = camera_dict, [int(width), int(height)]
        self._write_meta()

    def frame(self, frame_no, t, frame_bgr, people, ids, scores, target, state):
        """people: DetectedPerson list. frame_bgr is kept by reference (the booth never draws on it)."""
        record = {"frame_no": int(frame_no), "time": float(t), "target": target, "state": state, "ids": list(ids),
                  "scores": [None if s is None else round(float(s), 4) for s in (scores or [None] * len(people))],
                  "people": [p.to_dict() for p in people]}
        self._put(("frame", record, frame_bgr if self.video else None))

    def heads(self, channels):
        """Writes the head samples that arrived since the last call. channels: slot -> relay_link.HeadChannel."""
        now = time.time()
        for slot, channel in channels.items():
            after = self._head_after.get(slot, now - 1.0)
            samples, offset = channel.window(after, now)
            new = [s for s in samples if s.pc_time > after]
            if not new:
                continue
            self._head_after[slot] = new[-1].pc_time
            for s in new:
                self._put(("head", dict(s.to_dict(offset), slot=slot), None))

    def event(self, kind, t=None, **fields):
        self._put(("event", dict({"type": kind, "time": time.time() if t is None else float(t)}, **fields), None))

    def close(self, timeout=10.0):
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout)
        LOG.info("Recording %s closed: %d frames, %d dropped", self.directory, self.frames_written, self.dropped)

    def _put(self, item):
        if self._closed:
            return
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            if item[0] == "frame":
                self.dropped += 1
            else:  # heads and events are small and must not be lost
                self._queue.put(item)

    # ---- writer thread ----

    def _write_meta(self):
        (self.directory / "meta.json").write_text(json.dumps(self.meta, indent=1, default=_json_default),
                                                 encoding="utf-8")

    def _run(self):
        import cv2
        writer = None
        files = {name: open(self.directory / f"{name}.jsonl", "a", encoding="utf-8")
                 for name in ("frames", "heads", "events")}
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    return
                kind, record, image = item
                if kind == "frame":
                    if image is not None:
                        if writer is None:
                            h, w = image.shape[:2]
                            writer = cv2.VideoWriter(str(self.directory / "video.mp4"),
                                                     cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                        writer.write(image)
                    record["i"] = self.frames_written
                    self.frames_written += 1
                    files["frames"].write(_line(record))
                elif kind == "head":
                    files["heads"].write(_line(record))
                else:
                    files["events"].write(_line(record))
                    for f in files.values():  # events are rare: make the files readable mid-session
                        f.flush()
        finally:
            if writer is not None:
                writer.release()
            for f in files.values():
                f.close()


# ---- reading back ----

def _read_jsonl(path):
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except ValueError:  # a line cut off when the app was killed
                    LOG.warning("%s: skipped an unreadable line", path)
    return out


@dataclass
class RecordedSession:
    directory: Path
    meta: dict
    frames: list                               # frames.jsonl records; "people" as shot.DetectedPerson
    heads: dict = field(default_factory=dict)  # slot -> head sample dicts in arrival order
    events: list = field(default_factory=list)

    @property
    def times(self):
        return np.array([f["time"] for f in self.frames], float)

    def frame_index(self, t):
        """Index (into frames) of the frame nearest time t, or None when there are no frames."""
        if not self.frames:
            return None
        return int(np.argmin(np.abs(self.times - float(t))))

    def head_window(self, slot, start, end):
        """Head samples of `slot` that arrived in [start, end] (PC time), as relay_link.HeadChannel.window."""
        return [s for s in self.heads.get(slot, []) if start <= s["pc_time"] <= end]

    def shots(self):
        return [e for e in self.events if e["type"] == "shot"]

    def video_frames(self):
        """Yields (frames index, BGR image) in order. Needs video.mp4."""
        import cv2
        path = self.directory / (self.meta.get("video") or "video.mp4")
        cap = cv2.VideoCapture(str(path))
        try:
            i = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    return
                yield i, image
                i += 1
        finally:
            cap.release()


def load_session(path):
    from .shot import DetectedPerson
    directory = Path(path)
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{directory} is not a recorded session (no meta.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT_VERSION:
        raise ValueError(f"{directory}: recording format {meta.get('format')}, this code reads {FORMAT_VERSION}")
    frames = _read_jsonl(directory / "frames.jsonl")
    for f in frames:
        f["people"] = [DetectedPerson(np.asarray(p["image"], float), np.asarray(p["world"], float),
                                      np.asarray(p["visibility"], float)) for p in f["people"]]
    frames.sort(key=lambda f: f["i"])
    heads = {}
    for s in _read_jsonl(directory / "heads.jsonl"):
        heads.setdefault(s["slot"], []).append(s)
    return RecordedSession(directory, meta, frames, heads, _read_jsonl(directory / "events.jsonl"))
