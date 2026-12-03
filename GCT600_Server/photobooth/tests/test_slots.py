"""Per-slot pose ports: who wears which Quest, and the fan-out sending that person.

    cd GCT600_Server
    python -m unittest photobooth.tests.test_slots
"""

import json
import socket
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from photobooth.app import slots_for_people
from photobooth.camera import CameraModel
from photobooth.refiners import PlaceholderRefiner
from photobooth.tests.fakes import person, t_pose
from photobooth.tests.test_integration import free_port


class FakeChannel:
    def __init__(self, position):
        self.position = position

    def latest(self):
        return None if self.position is None else SimpleNamespace(position=self.position)


ASSOCIATE = PlaceholderRefiner()._associate


class SlotsForPeopleTests(unittest.TestCase):
    def test_label_slots_without_calibration(self):
        people = [person(t_pose(), (200, 240)), person(t_pose(), (450, 240))]
        heads = {"A": FakeChannel(None), "B": FakeChannel(None)}
        out = slots_for_people(people, ["P0", "P1"], heads, None, 640, 480, {"P0": "A", "P1": "B"}, ASSOCIATE)
        self.assertEqual(out, {"A": 0, "B": 1})
        out = slots_for_people(people[1:], ["P1"], heads, None, 640, 480, {"P0": "A", "P1": "B"}, ASSOCIATE)
        self.assertEqual(out, {"B": 0})

    def test_calibrated_camera_follows_the_heads_not_the_positions(self):
        camera = CameraModel(640, 480, 500, 500, 320, 240, pose_calibrated=True)
        # Two people; their eyes project where the Quest heads are, but A stands on the right.
        left, right = person(t_pose(), (200, 300)), person(t_pose(), (450, 300))
        def head_at(p):
            eyes = (p.image[2, :2] + p.image[5, :2]) * 0.5 * (640, 480)
            return camera.camera_to_reference((camera.pixel_ray(*eyes) * 2.0)[None])[0]
        heads = {"A": FakeChannel(head_at(right)), "B": FakeChannel(head_at(left))}
        out = slots_for_people([left, right], ["P0", "P1"], heads, camera, 640, 480, {"P0": "A", "P1": "B"},
                               ASSOCIATE)
        self.assertEqual(out, {"A": 1, "B": 0})


class FanoutPickTests(unittest.TestCase):
    def test_slot_port_sends_the_picked_person(self):
        from photobooth.pose_fanout import PoseFanout
        sp = SimpleNamespace(lock=threading.Lock(), current_face_result=None,
                             current_landmarks_result=None, depth_state=SimpleNamespace(cfg=None))
        index = {"value": 1}
        port = free_port()
        try:
            fanout = PoseFanout(sp, port, rate=60, pick=lambda: index["value"])
        except Exception as exc:  # depth_module needs GCT600_Server on sys.path
            self.skipTest(f"depth_module unavailable: {exc}")
        fanout.build = lambda result, depth, pose_index, face_result: {"who": result.pose_landmarks[pose_index],
                                                                       "face": face_result}
        sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        try:
            time.sleep(0.2)
            with sp.lock:
                sp.current_face_result = "face"
                sp.current_landmarks_result = SimpleNamespace(pose_landmarks=["left", "right"])
            reader = sock.makefile("r", encoding="utf-8")
            first = json.loads(reader.readline())
            self.assertEqual(first, {"who": "right", "face": None})  # not pose 0: no face depth
            index["value"] = None  # the wearer left: the last pose repeats
            with sp.lock:
                sp.current_landmarks_result = SimpleNamespace(pose_landmarks=["other"])
            for _ in range(5):
                self.assertEqual(json.loads(reader.readline())["who"], "right")
        finally:
            sock.close()


if __name__ == "__main__":
    unittest.main()
