"""Booth.gate / shot_timeout and HeadsetSteps: a visitor is shot only while their headset shows a shot.

    cd GCT600_Server
    python -m unittest photobooth.tests.test_headset_steps
"""

import time
import unittest

import numpy as np

from photobooth.booth import Booth
from photobooth.headset_steps import HeadsetSteps
from photobooth.skeleton import MP_NAMES, PoseTemplate
from photobooth.tests.fakes import arms_up, t_pose

ONES = np.ones(len(MP_NAMES))


def template(name, world):
    return PoseTemplate(name, [{"world": world, "visibility": ONES}])


def booth(timeout=None):
    return Booth(["a", "b", "c"], {t: template(t, arms_up()) for t in "abc"}, threshold=0.9, hold_seconds=0.5,
                 trigger="hold", cooldown_seconds=1.0, independent=True, shot_timeout=timeout)


GOOD = [(arms_up(), ONES)]
BAD = [(t_pose(), ONES)]


def run(b, start, end, people, ids=("A",), step=0.1):
    """Frames from start to end; the statuses that fired."""
    fired, t = [], start
    while t <= end + 1e-9:
        s = b.update(t, people, ids=list(ids), frame=t)
        if s.fire:
            fired.append(s)
        t = round(t + step, 6)
    return fired


class GateTests(unittest.TestCase):
    def test_closed_gate_never_shoots(self):
        b = booth()
        b.gate("A", False)
        self.assertEqual(run(b, 0.0, 3.0, GOOD), [])
        b.gate("A", True, 0)
        self.assertEqual(len(run(b, 3.1, 4.0, GOOD)), 1)
        self.assertEqual(b.progress_of("A"), 1)

    def test_progress_follows_the_headset_forward_only(self):
        b = booth()
        b.gate("A", True, 2)                      # the headset skipped to shot 3
        self.assertEqual(b.progress_of("A"), 2)
        b.gate("A", True, 0)                      # never back
        self.assertEqual(b.progress_of("A"), 2)
        fired = run(b, 0.0, 1.0, GOOD)
        self.assertEqual(fired[0].captures[0].target, "c")

    def test_timeout_takes_the_best_frame(self):
        b = booth(timeout=2.0)
        b.gate("A", True, 0)
        # Never holds the pose long enough: alternates good and bad frames, so the hold trigger never fires.
        fired, t = [], 0.0
        while t <= 2.5:
            s = b.update(t, GOOD if int(t * 10) % 2 == 0 else BAD, ids=["A"], frame=t)
            if s.fire:
                fired.append(s)
            t = round(t + 0.1, 6)
        self.assertEqual(len(fired), 1)
        capture = fired[0].captures[0]
        self.assertGreater(capture.score, 0.9)     # the best (good) frame, not the last one
        self.assertIn(capture.frame, [round(x * 0.1, 6) for x in range(0, 26, 2)])
        self.assertEqual(b.progress_of("A"), 1)

    def test_timeout_only_for_headset_paced_people(self):
        b = booth(timeout=1.0)
        self.assertEqual(run(b, 0.0, 3.0, BAD), [])  # no gate: as before, nobody is shot without matching

    def test_reset_person(self):
        b = booth()
        b.gate("A", True, 2)
        b.reset_person("A")
        self.assertEqual(b.progress_of("A"), 0)


class FakeBooth:
    def __init__(self):
        self.calls = []

    def gate(self, pid, allowed, shot=None):
        self.calls.append(("gate", pid, allowed, shot))

    def ungate(self, pid):
        self.calls.append(("ungate", pid))

    def reset_person(self, pid):
        self.calls.append(("reset", pid))


class StepsTests(unittest.TestCase):
    def steps(self):
        s = HeadsetSteps.__new__(HeadsetSteps)  # no relay connections
        s.stale_seconds, s._latest, s._visitor, s._step, s._channels, s.slots = 3.0, {}, {}, {}, [], ["A", "B"]
        import threading
        s._lock = threading.Lock()
        return s

    def test_apply(self):
        s, b = self.steps(), FakeBooth()
        s._on("A", {"slot": "A", "step": "Practice", "shot": 0, "visitor": "v1"})
        self.assertEqual(s.apply(b), [])
        self.assertIn(("gate", "A", False, None), b.calls)
        self.assertIn(("ungate", "B"), b.calls)       # no messages from B
        s._on("A", {"slot": "A", "step": "Shots", "shot": 1, "visitor": "v1"})
        b.calls.clear()
        s.apply(b)
        self.assertIn(("gate", "A", True, 1), b.calls)
        s._on("A", {"slot": "A", "step": "Welcome", "shot": 0, "visitor": "v2"})  # the next visitor
        self.assertEqual(s.apply(b), ["A"])
        self.assertIn(("reset", "A"), b.calls)
        self.assertTrue(s.idle("A") and s.idle("B"))

    def test_stale_messages_are_ignored(self):
        s = self.steps()
        s._latest["A"] = (time.monotonic() - 10.0, {"step": "Shots", "shot": 0})
        self.assertIsNone(s.current("A"))


if __name__ == "__main__":
    unittest.main()
