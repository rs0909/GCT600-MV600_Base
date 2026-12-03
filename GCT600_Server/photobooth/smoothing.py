"""One Euro filter (Casiez, Roussel, Vogel, CHI 2012) for MediaPipe landmarks sent to Unity.

A low-pass filter whose cutoff rises with speed: when a joint is still the cutoff is `min_cutoff` (Hz) and jitter is
smoothed away; when it moves fast the cutoff grows by `beta` per unit of speed, so a punch or a kick is not delayed.
Units: per second of the value's own unit (metres for world landmarks, image fractions for image landmarks).

Used by pose_fanout.PoseFanout on the poses streamed to the Quests (config "pose_smoothing"); the booth's own
matching keeps the raw landmarks so its triggers are not delayed.
"""
import math

import numpy as np


class OneEuro:
    def __init__(self, min_cutoff=1.2, beta=0.4, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = float(min_cutoff), float(beta), float(d_cutoff)
        self.reset()

    def reset(self):
        self._x = None
        self._dx = None
        self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, float)
        if self._x is None or self._x.shape != x.shape or t <= self._t:
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1.0 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * np.abs(self._dx)
        a = 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))
        self._x = a * x + (1.0 - a) * self._x
        self._t = t
        return self._x.copy()


class LandmarkSmoother:
    """Smooths a pose payload's "landmarks" and "world_landmarks" (lists of {"x", "y", "z", ...}) in place.
    Starts over when the person changes (`key`) or after a gap of more than `max_gap` seconds."""

    def __init__(self, min_cutoff=1.2, beta=0.4, d_cutoff=1.0, max_gap=0.5):
        self.max_gap = float(max_gap)
        self.filters = {name: OneEuro(min_cutoff, beta, d_cutoff) for name in ("landmarks", "world_landmarks")}
        self._key, self._t = None, None

    def __call__(self, payload, t, key=None):
        if key != self._key or self._t is None or t - self._t > self.max_gap:
            for f in self.filters.values():
                f.reset()
        self._key, self._t = key, t
        for name, f in self.filters.items():
            points = payload.get(name)
            if not points:
                continue
            xyz = np.array([[p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0)] for p in points], float)
            smooth = f(t, xyz)
            for p, (x, y, z) in zip(points, smooth):
                p["x"], p["y"], p["z"] = float(x), float(y), float(z)
        return payload
