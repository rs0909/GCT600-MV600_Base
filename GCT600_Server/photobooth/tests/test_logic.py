"""Unit tests without network or camera.

    cd GCT600_Server
    python -m unittest discover -s photobooth/tests -t .
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from photobooth.booth import Booth, Countdown, PeakTrigger
from photobooth.camera import CameraModel
from photobooth.ghost import ghost_points, make_card, photo_crop, pixels_per_metre
from photobooth.refiners import PlaceholderRefiner, person_result
from photobooth.shot import Shot, position_ids, select_people
from photobooth.status import build_status
from photobooth.template_picker import motion_speed, save_template, similarity_curve, suggest_frames
from photobooth.skeleton import (IDX, MP_BONES, MP_NAMES, PoseTemplate, hidden_segments, match_people,
                                 pose_similarity)
from photobooth.tests.fakes import arms_up, person, t_pose

ONES = np.ones(len(MP_NAMES))


def template(name, *worlds):
    return PoseTemplate(name, [{"world": w, "visibility": ONES} for w in worlds])


class SkeletonTests(unittest.TestCase):
    def test_same_pose_scores_one_and_different_pose_scores_low(self):
        t = {"world": t_pose(), "visibility": ONES}
        self.assertAlmostEqual(pose_similarity(t, t_pose(), ONES), 1.0, places=6)
        self.assertLess(pose_similarity(t, arms_up(), ONES), 0.8)

    def test_body_size_does_not_matter(self):
        t = {"world": t_pose(), "visibility": ONES}
        self.assertAlmostEqual(pose_similarity(t, t_pose() * 1.3, ONES), 1.0, places=6)

    def test_hidden_limbs_score_zero(self):
        vis = ONES.copy()
        for name in ("left_elbow", "right_elbow", "left_knee", "right_knee", "left_wrist", "right_wrist"):
            vis[IDX[name]] = 0.0
        self.assertEqual(pose_similarity({"world": t_pose(), "visibility": ONES}, t_pose(), vis), 0.0)

    def test_two_person_template_finds_the_swapped_assignment(self):
        tpl = template("duo", t_pose(), arms_up())
        score, assignment = match_people(tpl, [(arms_up(), ONES), (t_pose(), ONES)])
        self.assertAlmostEqual(score, 1.0, places=6)
        self.assertEqual(assignment, [1, 0])
        self.assertEqual(match_people(tpl, [(t_pose(), ONES)]), (0.0, None))

    def test_a_template_without_legs_matches_any_upright_pose(self):
        """Why templates must show the whole body: hidden limbs are left out of the comparison."""
        vis = ONES.copy()
        for name in ("left_knee", "right_knee", "left_ankle", "right_ankle", "left_elbow", "right_elbow"):
            vis[IDX[name]] = 0.0
        self.assertEqual(hidden_segments(arms_up(), vis),
                         ["L upper arm", "L forearm", "R upper arm", "R forearm", "L thigh", "L shin", "R thigh", "R shin"])
        self.assertEqual(hidden_segments(arms_up(), ONES), [])
        self.assertGreater(pose_similarity({"world": arms_up(), "visibility": vis}, t_pose(), ONES), 0.95)

    def test_template_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pose1.json"
            template("pose1", arms_up()).save(path)
            loaded = PoseTemplate.load(path)
        self.assertEqual(loaded.name, "pose1")
        np.testing.assert_allclose(loaded.people[0]["world"], arms_up(), atol=1e-5)


class BoothTests(unittest.TestCase):
    def setUp(self):
        self.booth = Booth(["a", "b"], {"a": template("a", arms_up())}, threshold=0.9, hold_seconds=0.5, trigger="hold",
                           cooldown_seconds=1.0)

    def test_shot_fires_only_after_holding_the_pose(self):
        good = [(arms_up(), ONES)]
        self.assertFalse(self.booth.update(0.0, good).fire)
        self.assertAlmostEqual(self.booth.update(0.25, good).hold, 0.5)
        self.assertFalse(self.booth.update(0.3, [(t_pose(), ONES)]).fire)  # broke the pose: timer restarts
        self.assertFalse(self.booth.update(0.4, good).fire)
        status = self.booth.update(0.95, good)
        self.assertTrue(status.fire)
        self.assertEqual((status.shot_index, status.target, status.matched), (0, "a", [0]))

    def test_cooldown_then_missing_template_then_done(self):
        good = [(arms_up(), ONES)]
        self.booth.update(0.0, good)
        self.assertTrue(self.booth.update(0.6, good).fire)
        self.assertEqual(self.booth.update(1.0, good).state, "cooldown")
        self.assertEqual(self.booth.update(1.7, good).state, "no-template")
        self.assertTrue(self.booth.update(1.8, [], manual=True).fire)
        self.assertEqual(self.booth.update(5.0, good).state, "done")
        self.booth.reset()
        self.assertEqual(self.booth.update(6.0, good).target, "a")


class ExpertTemplateTests(unittest.TestCase):
    """A one-person template copied by two people: each is scored on their own."""

    def booth(self, rule):
        return Booth(["a"], {"a": template("a", arms_up())}, threshold=0.9, hold_seconds=0.5, rule=rule,
                     trigger="hold")

    def test_all_needs_everyone_and_any_needs_one(self):
        one_wrong = [(arms_up(), ONES), (t_pose(), ONES)]
        both_right = [(arms_up(), ONES), (arms_up() * 1.1, ONES)]
        for rule, fires_with_one_wrong in (("all", False), ("any", True)):
            booth = self.booth(rule)
            status = booth.update(0.0, one_wrong)
            self.assertAlmostEqual(status.scores[0], 1.0, places=6)
            self.assertLess(status.scores[1], 0.8)
            self.assertEqual(booth.update(0.6, one_wrong).fire, fires_with_one_wrong, rule)
        booth = self.booth("all")
        booth.update(0.0, both_right)
        status = booth.update(0.6, both_right)
        self.assertTrue(status.fire)
        self.assertEqual(status.matched, [0, 1])

    def test_each_person_is_shot_alone_then_the_next_target_starts(self):
        booth = Booth(["a", "b"], {"a": template("a", arms_up())}, threshold=0.9, hold_seconds=0.5,
                      cooldown_seconds=1.0, rule="each", trigger="hold")
        ids = ["P0", "P1"]
        p0_only = [(arms_up(), ONES), (t_pose(), ONES)]
        both = [(arms_up(), ONES), (arms_up(), ONES)]
        self.assertFalse(booth.update(0.0, p0_only, ids=ids).fire)
        status = booth.update(0.5, p0_only, ids=ids)
        self.assertTrue(status.fire)
        self.assertEqual(status.captures[0].indices, [0])
        self.assertEqual((status.matched, status.taken, status.shot_index), ([0], [True, False], 0))
        # P0 keeps posing but is not shot again; P1 now copies the pose.
        status = booth.update(0.6, both, ids=ids)
        self.assertFalse(status.fire)
        self.assertEqual(status.holds, [1.0, 0.0])
        self.assertEqual(booth.current_target, "a")
        status = booth.update(1.1, both, ids=ids)
        self.assertEqual((status.matched, status.taken, status.shot_index), ([1], [True, True], 0))
        self.assertEqual(booth.current_target, "b")  # both have their shot of "a"
        self.assertEqual(booth.update(1.5, both, ids=ids).state, "cooldown")

    def test_each_moves_on_when_the_only_person_in_view_is_shot(self):
        booth = Booth(["a", "b"], {"a": template("a", arms_up())}, threshold=0.9, hold_seconds=0.5, rule="each",
                      trigger="hold")
        booth.update(0.0, [(arms_up(), ONES)], ids=["P1"])
        status = booth.update(0.5, [(arms_up(), ONES)], ids=["P1"])
        self.assertTrue(status.fire)
        self.assertEqual(booth.current_target, "b")

    def test_each_manual_shot_with_nobody_takes_the_whole_frame(self):
        booth = Booth(["a"], {}, rule="each")
        status = booth.update(0.0, [], manual=True)
        self.assertTrue(status.fire)
        self.assertIsNone(status.captures[0].indices)


    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            self.booth("most")

    def test_status_message_for_unity(self):
        booth = self.booth("all")
        people = [person(arms_up(), (200, 240)), person(t_pose(), (440, 240))]
        status = booth.update(0.0, [(p.world, p.visibility) for p in people])
        msg = build_status("s1", status, booth.templates["a"], people, 0.9, "all",
                           {"depth_weight": 0.5, "min_visibility": 0.5}, countdown=None)
        self.assertEqual((msg["target"], msg["state"], msg["countdown"], len(msg["template"])), ("a", "matching", -1.0, 1))
        self.assertEqual(len(msg["template"][0]["segments"]), 10 * 2 * 3)
        first, second = msg["people"]
        self.assertTrue(first["ok"])
        self.assertFalse(second["ok"])
        self.assertTrue(all(c > 0.99 for c in first["segment_scores"]))
        self.assertTrue(any(c < 0.5 for c in second["segment_scores"]))  # the arms are off
        # Unity axes: y up, so the raised wrist (end of the left forearm segment, index 3) is above the hip.
        seg = np.array(first["segments"]).reshape(10, 2, 3)
        self.assertGreater(seg[3, 1, 1], 0.5)


class GhostTests(unittest.TestCase):
    def test_ghost_of_the_same_pose_lies_on_the_person(self):
        live = person(t_pose(), (300, 250), px_per_m=180)
        scale = pixels_per_metre(live, 640, 480)
        self.assertAlmostEqual(scale, 180, places=3)
        hip = (live.image[IDX["left_hip"], :2] + live.image[IDX["right_hip"], :2]) * 0.5 * (640, 480)
        np.testing.assert_allclose(ghost_points(t_pose(), hip, scale), live.image[:, :2] * (640, 480), atol=1e-6)

    def test_card_and_photo_crop(self):
        self.assertEqual(make_card(arms_up(), None, 120).shape, (120, 120, 3))
        frame = np.zeros((480, 640, 3), np.uint8)
        crop = photo_crop(frame, [person(t_pose(), (320, 240))])
        self.assertLess(crop.shape[0], 480)
        self.assertEqual(make_card(arms_up(), crop, 120).shape, (120, 120, 3))


def blend(a, b, t):
    """A pose part way between two poses, like a frame in the middle of a movement."""
    return a * (1 - t) + b * t


class PeakTests(unittest.TestCase):
    def test_trigger_returns_the_peak_frame_after_the_pass(self):
        trigger = PeakTrigger(threshold=0.9, enter=0.75, drop=0.04, settle_seconds=0.4)
        scores = [0.5, 0.7, 0.8, 0.88, 0.95, 0.97, 0.93, 0.85, 0.7, 0.5]
        fired = [(i, trigger.update(i * 0.033, s, f"frame{i}")) for i, s in enumerate(scores)]
        hits = [(i, best) for i, best in fired if best is not None]
        self.assertEqual(len(hits), 1)
        decided_at, (score, when, payload) = hits[0]
        self.assertEqual((score, payload), (0.97, "frame5"))  # the best frame, decided a few frames later
        self.assertGreater(decided_at, 5)

    def test_a_pass_below_the_threshold_is_not_a_shot(self):
        trigger = PeakTrigger(threshold=0.9)
        self.assertTrue(all(trigger.update(i * 0.033, s, i) is None
                            for i, s in enumerate([0.6, 0.8, 0.86, 0.88, 0.85, 0.7, 0.5, 0.4])))

    def test_a_still_pose_is_shot_once_it_stops_improving(self):
        trigger = PeakTrigger(threshold=0.9, settle_seconds=0.4)
        results = [trigger.update(i * 0.05, 0.95, i) for i in range(12)]
        hits = [i for i, best in enumerate(results) if best is not None]
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0] * 0.05, 0.45, delta=0.06)  # 0.4 s after the score levelled off

    def test_after_rearm_the_person_must_leave_the_pose_before_a_shot(self):
        for trigger in ("peak", "hold"):
            booth = Booth(["a", "b"], {"a": template("a", arms_up())}, rule="each", trigger=trigger, hold_seconds=0.2)
            booth.rearm()  # the template was just saved with this person in the pose
            fired = [booth.update(i * 0.05, [(arms_up(), ONES)], ids=["P0"], frame=i).fire for i in range(30)]
            self.assertFalse(any(fired), trigger)
            booth.update(1.6, [(t_pose(), ONES)], ids=["P0"], frame="out")  # steps out of the pose
            fired = [booth.update(1.7 + i * 0.05, [(arms_up(), ONES)], ids=["P0"], frame=i).fire for i in range(30)]
            self.assertTrue(any(fired), trigger)

    def test_rearm_also_waits_for_a_group_template(self):
        booth = Booth(["a"], {"a": template("a", arms_up(), t_pose())}, trigger="hold", hold_seconds=0.2)
        booth.rearm()
        duo = [(arms_up(), ONES), (t_pose(), ONES)]
        self.assertFalse(any(booth.update(i * 0.05, duo).fire for i in range(20)))
        booth.update(1.1, [(t_pose(), ONES), (t_pose(), ONES)])
        self.assertTrue(any(booth.update(1.2 + i * 0.05, duo).fire for i in range(20)))

    def test_kick_through_the_target_is_shot_at_its_peak(self):
        """Two people; P1 swings from a T pose through arms-up and back; P0 never gets there."""
        booth = Booth(["a", "b"], {"a": template("a", arms_up())}, rule="each", trigger="peak")
        ids = ["P0", "P1"]
        steps = [0.0, 0.3, 0.6, 0.8, 0.95, 1.0, 0.9, 0.7, 0.4, 0.0]
        shots = []
        for i, t in enumerate(steps):
            people = [(t_pose(), ONES), (blend(t_pose(), arms_up(), t), ONES)]
            status = booth.update(i * 0.033, people, ids=ids, frame=f"frame{i}")
            shots += [(c.frame, c.indices) for c in status.captures or []]
        self.assertEqual(shots, [("frame5", [1])])  # P1 at the top of the swing
        self.assertEqual(booth.current_target, "a")  # P0 still has to get their shot


class CountdownTests(unittest.TestCase):
    def test_due_once_after_the_delay_and_cancel(self):
        timer = Countdown(3.0)
        self.assertFalse(timer.due(0.0))
        self.assertIsNone(timer.remaining(0.0))
        timer.start(10.0)
        self.assertAlmostEqual(timer.remaining(11.0), 2.0)
        self.assertFalse(timer.due(12.9))
        self.assertTrue(timer.due(13.0))
        self.assertFalse(timer.due(13.1))  # fires once
        timer.start(20.0)
        timer.cancel()
        self.assertFalse(timer.running)
        self.assertFalse(timer.due(30.0))


class CameraTests(unittest.TestCase):
    def test_pixel_ray_and_project_round_trip_with_camera_pose(self):
        yaw = math.radians(30)
        cam = CameraModel.from_fov(640, 480, 60, position=(1, 1.2, -2),
                                   rotation=(0, math.sin(yaw / 2), 0, math.cos(yaw / 2)))
        ray = cam.pixel_ray(500, 100) * 3.0
        self.assertGreater(ray[1], 0)  # pixel above centre -> +y (up) in Unity axes
        point = cam.camera_to_reference(ray[None])[0]
        np.testing.assert_allclose(cam.project(point), (500, 100), atol=1e-6)
        self.assertIsNone(cam.project(cam.camera_to_reference(np.array([[0, 0, -1.0]]))[0]))

    def test_load_rescales_intrinsics(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "camera.json"
            path.write_text('{"width": 1280, "height": 720, "fx": 1000, "fy": 1000, "cx": 640, "cy": 360}')
            cam = CameraModel.load(path, 640, 360)
            self.assertEqual((cam.fx, cam.cx, cam.cy), (500, 320, 180))
            self.assertTrue(CameraModel.load(Path(d) / "missing.json", 640, 480).source.startswith("default"))


class SelectPeopleTests(unittest.TestCase):
    def test_keeps_the_two_nearest_people_left_to_right(self):
        # MediaPipe order: small passer-by, right person, left person.
        people = [person(t_pose(), (600, 200), px_per_m=60), person(arms_up(), (450, 240)),
                  person(t_pose(), (180, 240), px_per_m=180)]
        self.assertEqual(select_people(people, 2, 640, 480), [2, 1])
        self.assertEqual(select_people(people, 1, 640, 480), [1])
        self.assertEqual(select_people(people[:1], 2, 640, 480), [0])
        self.assertEqual(select_people([], 2, 640, 480), [])

    def test_position_ids_follow_the_image_half_for_one_person(self):
        left, right = person(t_pose(), (150, 240)), person(t_pose(), (500, 240))
        self.assertEqual(position_ids([left, right]), ["P0", "P1"])
        self.assertEqual(position_ids([right]), ["P1"])
        self.assertEqual(position_ids([left]), ["P0"])
        self.assertEqual(position_ids([]), [])


class PlaceholderTests(unittest.TestCase):
    def make_shot(self, people, quest):
        cam = CameraModel.from_fov(640, 480, 60)
        return Shot("s", 0, 4, "a", 1.0, np.zeros((480, 640, 3), np.uint8), 100.0, people, None, quest, cam)

    @staticmethod
    def head_entry(position):
        return {"channel": "x", "clock_offset": 0.0, "samples": [
            {"pc_time": 100.02, "quest_time": 100.0, "quest_time_on_pc": 100.0, "sequence": 1,
             "position": list(position), "rotation": [0, 0, 0, 1]}]}

    def test_eyes_land_on_the_matching_quest_head(self):
        cam = CameraModel.from_fov(640, 480, 60)
        # Two people: #0 on the left of the image, #1 on the right. Quest heads in reference space.
        left, right = person(t_pose(), (200, 240)), person(arms_up(), (440, 240))
        head_a = cam.camera_to_reference((cam.pixel_ray(440, 240 - 0.63 * 200) * 2.0)[None])[0]  # right person
        head_b = cam.camera_to_reference((cam.pixel_ray(200, 240 - 0.63 * 200) * 2.5)[None])[0]  # left person
        result = PlaceholderRefiner().refine(self.make_shot(
            [left, right], {"A": self.head_entry(head_a), "B": self.head_entry(head_b)}))
        by_slot = {p["slot"]: p for p in result["people"]}
        self.assertEqual(set(by_slot), {"A", "B"})
        for slot, head in (("A", head_a), ("B", head_b)):
            pos = np.array(by_slot[slot]["positions"]).reshape(-1, 3)
            eyes = (pos[IDX["left_eye"]] + pos[IDX["right_eye"]]) / 2
            np.testing.assert_allclose(eyes, head, atol=1e-4)
            self.assertEqual(by_slot[slot]["anchor"], "quest-head")
        # Arms-up person (A): wrists above the head in Unity axes.
        pos_a = np.array(by_slot["A"]["positions"]).reshape(-1, 3)
        self.assertGreater(pos_a[IDX["left_wrist"], 1], pos_a[IDX["nose"], 1])

    def test_without_quest_people_are_placed_at_the_default_depth(self):
        result = PlaceholderRefiner(default_depth=3.0).refine(self.make_shot([person(t_pose())], {}))
        p = result["people"][0]
        self.assertEqual((p["slot"], p["anchor"]), ("P0", "fixed-depth"))
        pos = np.array(p["positions"]).reshape(-1, 3)
        hip = (pos[IDX["left_hip"]] + pos[IDX["right_hip"]]) / 2
        np.testing.assert_allclose(hip, (0, 0, 3.0), atol=1e-6)
        self.assertEqual(len(p["bones"]), 2 * len(MP_BONES))
        self.assertEqual(result["stage"], "preview")

    def test_people_outside_the_template_are_still_in_the_photo(self):
        shot = self.make_shot([person(t_pose(), (200, 240)), person(arms_up(), (440, 240))], {})
        shot.matched = [1]
        result = PlaceholderRefiner().refine(shot)
        self.assertEqual(len(result["people"]), 2)
        first = np.array(result["people"][0]["positions"]).reshape(-1, 3)
        self.assertGreater(first[IDX["left_wrist"], 1], first[IDX["nose"], 1])  # matched (arms up) first

    def test_labels_name_people_without_a_quest(self):
        shot = self.make_shot([person(arms_up(), (440, 240))], {})
        shot.labels = ["P1"]
        self.assertEqual(PlaceholderRefiner().refine(shot)["people"][0]["slot"], "P1")

    def test_person_result_drops_bones_with_unknown_joints(self):
        r = person_result("A", "x", ["a", "b"], [[0, 0, 0], [1, 1, 1]], [("a", "b"), ("a", "zz")])
        self.assertEqual(r["bones"], [0, 1])
        self.assertEqual(r["positions"], [0, 0, 0, 1, 1, 1])


class TemplatePickerTests(unittest.TestCase):
    """A clip: standing still, one arm swing T pose -> arms up -> T pose (slowing at the top), standing still."""

    def clip(self):
        worlds = [t_pose()] * 20
        worlds += [blend(t_pose(), arms_up(), 0.5 - 0.5 * math.cos(2 * math.pi * k / 30)) for k in range(1, 30)]
        worlds += [t_pose()] * 20
        fps = 30.0
        return [[person(w)] for w in worlds], np.arange(len(worlds)) / fps, fps

    def test_the_top_of_the_swing_is_suggested_and_still_parts_are_not(self):
        frames, times, fps = self.clip()
        speed = motion_speed(frames, times, fps)
        self.assertEqual(len(suggest_frames(speed, fps)), 1)
        self.assertAlmostEqual(suggest_frames(speed, fps)[0], 20 + 14, delta=2)  # k = 15 is arms up

    def test_no_people_no_suggestions(self):
        self.assertEqual(suggest_frames(motion_speed([[]] * 10, np.arange(10) / 30, 30.0), 30.0), [])

    def test_saved_frame_scores_one_and_the_old_template_is_backed_up(self):
        frames, times, fps = self.clip()
        image = np.zeros((480, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as d:
            save_template(d, "pose1", frames[0], image, {"clip": "a.mp4", "frame": 0})
            path = save_template(d, "pose1", frames[34], image, {"clip": "a.mp4", "frame": 34})
            loaded = PoseTemplate.load(path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["source"]["frame"], 34)
            self.assertTrue((Path(d) / "pose1.jpg").exists())
            self.assertEqual(len(list((Path(d) / "backup").glob("pose1_*.json"))), 1)
        scores = similarity_curve(loaded, frames + [[]])
        self.assertEqual(int(np.nanargmax(scores)), 34)
        self.assertTrue(np.isnan(scores[-1]))
        self.assertTrue(np.all(np.isnan(similarity_curve(None, frames))))


if __name__ == "__main__":
    unittest.main()
