"""The last few seconds of camera frames, for refiners that need the movement around a shot (EgoExoMoCap)."""

import threading
from collections import deque

import numpy as np

from .skeleton import IDX


class FrameBuffer:
    """Thread-safe ring of (time, frame_bgr, people) for the last `seconds` (PC clock).

    Frames are kept by reference: the caller must not draw on a frame after adding it."""

    def __init__(self, seconds=5.0):
        self.seconds = seconds
        self._frames = deque()
        self._lock = threading.Lock()

    def add(self, t, frame_bgr, people):
        with self._lock:
            self._frames.append((t, frame_bgr, list(people)))
            while self._frames and self._frames[0][0] < t - self.seconds:
                self._frames.popleft()

    def window(self, start, end):
        with self._lock:
            return [f for f in self._frames if start <= f[0] <= end]


def _hip_px(person):
    return (person.image[IDX["left_hip"], :2] + person.image[IDX["right_hip"], :2]) * 0.5


def track(frames, shot_time, person, max_step=0.15):
    """The same person in every frame: starting from `person` at the frame nearest shot_time, each frame takes the
    detection whose hip centre (normalised image coordinates) is nearest to the previous one.

    Returns a list as long as frames with a DetectedPerson or None (lost: nobody within max_step)."""
    if not frames:
        return []
    start = int(np.argmin([abs(t - shot_time) for t, _, _ in frames]))
    out = [None] * len(frames)
    for direction in (1, -1):
        last = _hip_px(person)
        i = start if direction == 1 else start - 1
        while 0 <= i < len(frames):
            people = frames[i][2]
            if people:
                dists = [np.linalg.norm(_hip_px(p) - last) for p in people]
                k = int(np.argmin(dists))
                if dists[k] <= max_step:
                    out[i] = people[k]
                    last = _hip_px(people[k])
            i += direction
    return out
