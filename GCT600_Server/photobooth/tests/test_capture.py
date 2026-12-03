"""Tests of the capture-timing work: per-target triggers, session recording, reselection, replay evaluation.

    cd GCT600_Server
    python -m unittest discover -s photobooth/tests -t .
"""

import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from photobooth.booth import Booth, ExtremeTrigger, PeakTrigger, StillTrigger, kick_height, leg_extension
from photobooth.camera import CameraModel
from photobooth.refiners import EgoExoMoCapRefiner, build_refiners
from photobooth.relay_link import HeadSample
from photobooth.reselect import (choose_frame, from_mediapipe, load_template, named_directions, save_template,
                                 search_range, similarity_3d, template_path)
from photobooth.replay_eval import (Attempt, evaluate, labeller_agreement, read_labels, summarise, window_covers,
                                    within_share, write_outputs)
from photobooth.session_log import SessionRecorder, load_session
from photobooth.shot import Shot
from photobooth.skeleton import IDX, MP_NAMES, PoseTemplate
from photobooth.tests.fakes import arms_up, person, t_pose

ONES = np.ones(len(MP_NAMES))


def template(name, world):
    return PoseTemplate(name, [{"world": world, "visibility": ONES}])


def kick(height):
    """A side kick: the left ankle `height` metres above the hip (world y down), the knee between."""
    return t_pose(left_knee=(0.35, -height * 0.5, 0), left_ankle=(0.80, -height, 0))


# ---- triggers ----

class PerTargetTests(unittest.TestCase):
    def test_without_per_target_every_target_uses_the_booth_trigger(self):
        booth = Booth(["a", "b"], {}, trigger="peak")
        self.assertIsInstance(booth._make_trigger("a"), PeakTrigger)
        self.assertIsInstance(booth._make_trigger("b"), PeakTrigger)
        self.assertEqual(booth.options_for("a"), {})

    def test_per_target_trigger_threshold_and_scoring(self):
        booth = Booth(["a", "b"], {}, threshold=0.9, match_options={"depth_weight": 0.5},
                      per_target={"b": {"trigger": "extreme", "metric": "leg_extension", "threshold": 0.8,
                                        "depth_weight": 1.0}})
        self.assertIsInstance(booth._make_trigger("a"), PeakTrigger)
        trig = booth._make_trigger("b")
        self.assertIsInstance(trig, ExtremeTrigger)
        self.assertEqual(trig.threshold, 0.8)
        self.assertEqual(booth.threshold_for("a"), 0.9)
        self.assertEqual(booth.options_for("b"), {"depth_weight": 1.0})

    def test_wrong_per_target_settings_fail_at_start(self):
        with self.assertRaises(ValueError):
            Booth(["a"], {}, per_target={"a": {"trigger": "jump"}})
        with self.assertRaises(ValueError):
            Booth(["a"], {}, per_target={"a": {"trigger": "extreme", "metric": "elbow"}})


class StillTriggerTests(unittest.TestCase):
    def run_frames(self, trigger, worlds, heads=None, score=0.95):
        """(fired result, frame index it was decided on) or None."""
        for i, w in enumerate(worlds):
            head = None if heads is None else heads[i]
            fired = trigger.update(i / 30, score, i, pose=(w, ONES, head))
            if fired:
                return fired, i
        return None

    def test_a_still_pose_fires_after_hold_seconds_with_its_best_frame(self):
        scores = [0.92] * 10 + [0.97] + [0.93] * 30
        trig = StillTrigger(0.9, hold_seconds=0.5)
        decided = None
        for i, s in enumerate(scores):
            fired = trig.update(i / 30, s, i, pose=(arms_up(), ONES, None))
            if fired:
                decided = (fired, i)
                break
        self.assertIsNotNone(decided)
        self.assertGreaterEqual(decided[1] / 30, 0.5)  # decided once held for hold_seconds
        self.assertEqual(decided[0][2], 10)  # the best frame of the still stretch

    def test_moving_limbs_never_fire(self):
        worlds = [arms_up() + [0.03 * (i % 2), 0, 0] * (np.arange(len(MP_NAMES))[:, None] > 10) for i in range(40)]
        self.assertIsNone(self.run_frames(StillTrigger(0.9, hold_seconds=0.5, max_joint_speed=0.3), worlds))

    def test_a_moving_quest_head_blocks_the_shot(self):
        heads = [np.array([0.05 * i, 1.6, 2.0]) for i in range(40)]  # 1.5 m/s
        self.assertIsNone(self.run_frames(StillTrigger(0.9, hold_seconds=0.5, max_head_speed=0.3),
                                          [arms_up()] * 40, heads))
        still = [np.array([0, 1.6, 2.0])] * 40
        self.assertIsNotNone(self.run_frames(StillTrigger(0.9, hold_seconds=0.5), [arms_up()] * 40, still))

    def test_low_score_does_not_fire(self):
        self.assertIsNone(self.run_frames(StillTrigger(0.9, hold_seconds=0.3), [arms_up()] * 30, score=0.5))


class ExtremeTriggerTests(unittest.TestCase):
    def test_metrics(self):
        self.assertAlmostEqual(kick_height(t_pose(), ONES), -0.9)
        self.assertAlmostEqual(kick_height(kick(0.3), ONES), 0.3)
        self.assertAlmostEqual(leg_extension(t_pose(), ONES), 1.0)
        bent = t_pose(left_knee=(0.3, 0.3, 0), right_knee=(-0.3, 0.3, 0))
        self.assertLess(leg_extension(bent, ONES), 1.0)
        hidden = ONES.copy()
        hidden[[IDX["left_ankle"], IDX["right_ankle"]]] = 0
        self.assertIsNone(kick_height(t_pose(), hidden))

    def test_the_highest_kick_is_the_shot_not_the_best_score(self):
        trig = ExtremeTrigger(0.9, enter=0.75, settle_seconds=0.2)
        heights = [0.0, 0.1, 0.2, 0.3, 0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        scores = [0.8, 0.92, 0.99, 0.93, 0.92, 0.91, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
        fired = None
        for i, (h, s) in enumerate(zip(heights, scores)):
            fired = fired or trig.update(i / 30, s, i, pose=(kick(h), ONES))
        self.assertIsNotNone(fired)
        self.assertEqual(fired[2], 3)  # the 0.3 m frame, though frame 2 scored higher

    def test_a_pass_below_min_score_takes_no_shot(self):
        trig = ExtremeTrigger(0.9, enter=0.75, settle_seconds=0.1)
        for i, s in enumerate([0.8, 0.85, 0.88, 0.85, 0.5, 0.3, 0.2]):
            self.assertIsNone(trig.update(i / 30, s, i, pose=(kick(0.3), ONES)))

    def test_booth_passes_poses_to_the_trigger(self):
        booth = Booth(["k"], {"k": template("k", kick(0.3))}, per_target={"k": {"trigger": "extreme",
                                                                                 "settle_seconds": 0.1}})
        captures = []
        for i, h in enumerate([0.0, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]):
            status = booth.update(i / 30, [(kick(0.3), ONES, None)], ids=["P0"], frame=i)
            captures += status.captures or []
        self.assertEqual(len(captures), 1)


# ---- reselection ----

SMPL_LIKE = ["pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "nose"]


def smpl_like(world):
    """MediaPipe-style world (y down) as named points in Unity-like axes (y up), SMPL_LIKE names."""
    pts = []
    for n in SMPL_LIKE:
        p = (world[IDX["left_hip"]] + world[IDX["right_hip"]]) / 2 if n == "pelvis" else world[IDX[n]]
        pts.append([p[0], -p[1], p[2]])
    return np.asarray(pts).reshape(-1).tolist()


class ReselectTests(unittest.TestCase):
    def setUp(self):
        self.template = {"names": SMPL_LIKE, "positions": smpl_like(arms_up()), "source": "egoexomocap"}

    def test_directions_from_names_and_identical_pose_scores_one(self):
        dirs, valid = named_directions(SMPL_LIKE, smpl_like(t_pose()))
        self.assertTrue(valid.all())
        np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0)
        self.assertAlmostEqual(similarity_3d(self.template, SMPL_LIKE, smpl_like(arms_up())), 1.0)
        self.assertLess(similarity_3d(self.template, SMPL_LIKE, smpl_like(t_pose())), 0.9)

    def test_missing_names_count_as_misses(self):
        names = [n for n in SMPL_LIKE if "wrist" not in n]
        pts = np.asarray(smpl_like(arms_up())).reshape(-1, 3)
        keep = [i for i, n in enumerate(SMPL_LIKE) if "wrist" not in n]
        score = similarity_3d(self.template, names, pts[keep].reshape(-1))
        self.assertAlmostEqual(score, 0.8)  # 8 of the 10 limbs, all matching

    def test_search_range_is_clipped_to_the_window(self):
        self.assertEqual(search_range(50, 96, 15, 9), (35, 59))
        self.assertEqual(search_range(90, 96, 15, 9), (75, 95))
        self.assertEqual(search_range(3, 96, 15, 9), (0, 12))
        self.assertEqual(search_range(200, 96, 15, 9), (80, 95))  # candidate past the end is clamped

    def test_choose_frame_stays_inside_the_range(self):
        frames = [smpl_like(t_pose())] * 96
        frames = list(frames)
        frames[80] = smpl_like(arms_up())   # in range of candidate 86 (before 15)
        frames[40] = smpl_like(arms_up())   # out of range
        best, scores = choose_frame(self.template, SMPL_LIKE, frames, 86, 15, 9)
        self.assertEqual(best, 80)
        self.assertNotIn(40, scores)
        best, _ = choose_frame(self.template, SMPL_LIKE, frames, 86, 3, 9)
        self.assertEqual(best, 86)  # nothing better within 3 frames before

    def test_ties_and_small_gains_keep_the_candidate(self):
        frames = [smpl_like(arms_up())] * 20
        self.assertEqual(choose_frame(self.template, SMPL_LIKE, frames, 10, 5, 5)[0], 10)
        frames = [smpl_like(t_pose())] * 20
        frames[8] = smpl_like(arms_up())
        self.assertEqual(choose_frame(self.template, SMPL_LIKE, frames, 10, 5, 5, min_gain=0.9)[0], 10)

    def test_mediapipe_fallback_and_saved_template(self):
        camera = CameraModel(640, 480, 500, 500, 320, 240, pose_calibrated=True)
        tp = {"world": arms_up(), "visibility": ONES}
        fallback = from_mediapipe(tp, camera, "p")
        # An unrotated camera: the MediaPipe pose (y down) is the same pose in Unity axes.
        self.assertAlmostEqual(similarity_3d(self.template, fallback["names"], fallback["positions"]), 1.0)
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(load_template(d, "p", camera))  # no templates at all
            template("p", arms_up()).save(Path(d) / "p.json")
            self.assertEqual(load_template(d, "p", camera)["source"], "mediapipe")
            self.assertIsNone(load_template(d, "p", camera, fallback=False))
            self.assertIsNone(load_template(d, "p", CameraModel(640, 480, 500, 500, 320, 240)))  # not calibrated
            save_template(template_path(d, "p"), self.template)
            self.assertEqual(load_template(d, "p", camera)["source"], "egoexomocap")


class RefinerReselectTests(unittest.TestCase):
    def shot(self, directory):
        camera = CameraModel(640, 480, 500, 500, 320, 240, pose_calibrated=False)
        quest = {"A": {"samples": [{"pc_time": 1.0, "quest_time_on_pc": None, "position": [0, 1.6, 2],
                                    "rotation": [0, 0, 0, 1]}]}}
        return Shot("s", 0, 4, "pose1", 0.9, np.zeros((480, 640, 3), np.uint8), 10.0, [person(t_pose())], [0],
                    quest=quest, camera=camera, labels=["P0"], directory=directory)

    def refiner(self, d, mode, **reselect):
        save_template(template_path(d, "pose1"), {"names": SMPL_LIKE, "positions": smpl_like(arms_up()),
                                                  "source": "egoexomocap"})
        r = EgoExoMoCapRefiner(reselect=dict({"enabled": True, "templates_dir": d}, **reselect))
        frames = [smpl_like(t_pose())] * 96
        frames[80] = smpl_like(arms_up())
        times = [10.0 + (i - 86) / 30 for i in range(96)]
        self.requests = []

        def post(request):
            self.requests.append(request)
            return {"ok": True, "mode": mode, "names": SMPL_LIKE, "positions": frames[86], "bones": [],
                    "frame": 86, "window": {"times": times, "positions": frames}}
        r._post = post
        return r

    def test_reselect_moves_b_to_the_best_frame_and_logs_both(self):
        with tempfile.TemporaryDirectory() as d:
            shot = self.shot(Path(d))
            result = self.refiner(d, "ego+exo").refine(shot)
            self.assertTrue(self.requests[0]["all_frames"])
            self.assertEqual(result["people"][0]["positions"], [round(v, 5) for v in smpl_like(arms_up())])
            entry = result["reselect"][0]
            self.assertEqual((entry["candidate_frame"], entry["selected_frame"]), (86, 80))
            self.assertAlmostEqual(result["selected_time"], 10.0 - 6 / 30)
            self.assertAlmostEqual(result["candidate_time"], 10.0)
            self.assertTrue((Path(d) / "window_egoexomocap_P0.json").exists())

    def test_head_only_results_are_not_reselected(self):
        with tempfile.TemporaryDirectory() as d:
            result = self.refiner(d, "ego").refine(self.shot(Path(d)))
            self.assertNotIn("reselect", result)
            self.assertNotIn("selected_time", result)

    def test_off_by_default_and_no_window_requested(self):
        r = EgoExoMoCapRefiner()
        self.assertFalse(r.reselect["enabled"])
        self.assertFalse(r.save_window)
        refiners = build_refiners(["egoexomocap"], {"egoexomocap": {"reselect": {"enabled": True}},
                                                    "templates_dir": "x/templates"})
        self.assertEqual(refiners[0].reselect["templates_dir"], "x/templates")


# ---- session recording ----

class FakeChannel:
    channel = "head-A"

    def __init__(self):
        self.samples = []

    def window(self, start, end):
        return [s for s in self.samples if start <= s.pc_time <= end], 0.5


class SessionLogTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            rec = SessionRecorder(d, "sess", config={"match": {"threshold": 0.9}}, video=True)
            rec.set_camera(CameraModel(64, 48, 50, 50, 32, 24).to_dict(), 64, 48)
            ch = FakeChannel()
            now = time.time()
            for i in range(5):
                ch.samples.append(HeadSample(now - 0.5 + i * 0.05, 100.0 + i, i, (0, 1.6, 2), (0, 0, 0, 1)))
            rec.heads({"A": ch})
            rec.heads({"A": ch})  # nothing new: no duplicates
            image = np.zeros((48, 64, 3), np.uint8)
            for i in range(3):
                rec.frame(i + 1, now + i / 30, image, [person(t_pose(), size=(64, 48))], ["P0"], [0.5 + i * 0.1],
                          "pose1", "matching")
            rec.event("shot", now + 1 / 30, target="pose1", frame_time=now + 1 / 30, labels=["P0"])
            rec.close()
            s = load_session(Path(d) / "sess")
            self.assertEqual(len(s.frames), 3)
            self.assertEqual([f["i"] for f in s.frames], [0, 1, 2])
            self.assertAlmostEqual(s.frames[2]["scores"][0], 0.7)
            np.testing.assert_allclose(s.frames[0]["people"][0].world, t_pose(), atol=1e-5)
            self.assertEqual(len(s.heads["A"]), 5)
            self.assertAlmostEqual(s.heads["A"][0]["quest_time_on_pc"], 100.5)
            self.assertEqual(s.frame_index(s.shots()[0]["frame_time"]), 1)
            self.assertEqual(s.meta["image_size"], [64, 48])
            self.assertEqual(sum(1 for _ in s.video_frames()), 3)

    def test_unknown_format_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "meta.json").write_text(json.dumps({"format": 99}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_session(d)


# ---- evaluation ----

class MetricTests(unittest.TestCase):
    def test_window_coverage(self):
        # Window: 86 frames before the shot (2.87 s) and 9 after (0.3 s).
        self.assertTrue(window_covers(10.0, 10.0 - 2.8, 10.0 + 0.3, 0.3))
        self.assertFalse(window_covers(10.0, 10.0 - 3.0, 10.0, 0.3))
        self.assertFalse(window_covers(10.0, 9.5, 10.5, 0.3))
        self.assertTrue(window_covers(10.0, 9.5, 10.5, 0.6))

    def test_within_share_and_summary(self):
        self.assertEqual(within_share([0, 1, -2, 5], 2), 0.75)
        rows = [{"strategy": "s", "pose": "p", "error": e, "covered": c, "fallback": f}
                for e, c, f in [(0, True, False), (2, True, False), (-4, False, True), (1, True, False)]]
        summary = {(r["strategy"], r["pose"]): r for r in summarise(rows)}
        s = summary[("s", "all")]
        self.assertEqual(s["attempts"], 4)
        self.assertEqual(s["median_abs_error"], 1.5)
        self.assertEqual(s["within_2"], 0.75)
        self.assertEqual(s["window_coverage"], 0.75)
        self.assertEqual(s["fallback"], 0.25)

    def test_labels_merge_labellers_and_agreement(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "labels.csv"
            path.write_text("session,pose,labeller,start,hold,end\n"
                            "s1,pose1,kim,10,20,30\ns1,pose1,lee,12,23,31\ns1,pose1,kim,100,110,120\n",
                            encoding="utf-8")
            attempts = read_labels(path)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0].hold, 21.5)
            self.assertEqual((attempts[0].start, attempts[0].end), (10, 31))
            self.assertEqual(labeller_agreement(attempts), (3.0, 1))
            path.write_text("session,pose,labeller,start,hold,end\ns1,pose1,kim,10,40,30\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_labels(path)


class ReplayEndToEndTests(unittest.TestCase):
    def test_record_replay_evaluate(self):
        """A recorded session with one held pose: every strategy shoots near the labelled frame."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            templates = d / "templates"
            template("pose1", arms_up()).save(templates / "pose1.json")
            config = {"match": {"threshold": 0.9, "hold_seconds": 0.3, "depth_weight": 0.5, "min_visibility": 0.5,
                                "trigger": "peak", "enter": 0.75, "drop": 0.04, "settle_seconds": 0.3},
                      "per_target": {}, "egoexomocap": {"after": 0.3, "label_slots": {"P0": "A"}}}
            rec = SessionRecorder(d / "rec", "sess", config=config, video=False)
            t0 = 1000.0
            for i in range(60):  # 0-19 standing, 20-44 arms up, 45- standing
                pose = arms_up() if 20 <= i < 45 else t_pose()
                rec.frame(i, t0 + i / 30, None, [person(pose)], ["P0"], [None], "pose1", "matching")
            rec.close()
            session = load_session(d / "rec" / "sess")
            attempts = [Attempt("sess", "pose1", "", {"kim": (18, 30, 47)})]
            rows = evaluate({"sess": session}, attempts, [{"name": "current"}, {"name": "hold",
                            "match": {"trigger": "hold"}}, {"name": "still", "match": {"trigger": "still"}}],
                            templates)
            self.assertEqual([r["strategy"] for r in rows], ["current", "hold", "still"])
            for r in rows:
                self.assertFalse(r["fallback"], r)
                self.assertTrue(20 <= r["shot"] < 45, r)
                # The window ends 0.3 s (9 frames) after the shot: it holds the end at 47 only from shot 38 on.
                self.assertEqual(r["covered"], r["shot"] >= 38)
            summary = write_outputs(d / "out", rows, attempts)
            self.assertTrue((d / "out" / "summary.csv").exists())
            self.assertTrue((d / "out" / "cdf.png").exists())
            self.assertTrue(any(s["pose"] == "all" for s in summary))

    def test_reselect_with_a_fake_server(self):
        from photobooth.replay_eval import egoexo_reselect
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            rec = SessionRecorder(d, "sess", config={}, video=False)
            for i in range(100):
                rec.frame(i, 1000.0 + i / 30, None, [person(t_pose())], ["P0"], [None], "pose1", "matching")
            rec.close()
            session = load_session(d / "sess")
            session.heads["A"] = [{"pc_time": 1000.0 + i / 30, "quest_time_on_pc": 1000.0 + i / 30,
                                   "position": [0, 1.6, 2], "rotation": [0, 0, 0, 1]} for i in range(100)]
            tpl = {"names": SMPL_LIKE, "positions": smpl_like(arms_up())}

            def infer(request):
                t = request["shot_time"]
                times = [t + (i - 86) / 30 for i in range(96)]
                frames = [smpl_like(arms_up()) if i == 82 else smpl_like(t_pose()) for i in range(96)]
                return {"ok": True, "names": SMPL_LIKE, "frame": 86, "window": {"times": times, "positions": frames}}

            new = egoexo_reselect(session, Attempt("sess", "pose1", "", {}), 60, tpl,
                                  {"label_slots": {"P0": "A"}}, infer)
            self.assertEqual(new, 56)


if __name__ == "__main__":
    unittest.main()


class RecordingEndToEndTests(unittest.TestCase):
    """The booth app with "record" on, a manual shot, then the evaluation CLI on the recording."""

    def test_app_records_and_the_recording_replays(self):
        import cv2
        from photobooth import app, replay_eval
        from photobooth.tests.test_integration import FakeEgoExoServer, FakeQuest, RelayFixture
        relay = RelayFixture()
        quest = FakeQuest(relay.port, "head-A", (0.0, 1.6, 2.0))
        quest.start()
        egoexo = FakeEgoExoServer()
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                video = d / "blank.avi"
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
                for i in range(45):
                    writer.write(np.full((480, 640, 3), 90 + i, np.uint8))
                writer.release()
                template("pose1", arms_up()).save(d / "templates" / "pose1.json")
                config = d / "config.json"
                config.write_text(json.dumps({
                    "templates_dir": str(d / "templates"), "output_dir": str(d / "out"),
                    "camera_file": str(d / "camera.json"), "targets": ["pose1", "pose2"],
                    "relay": {"port": relay.port}, "quest_window": {"before": 1.0, "after": 0.3},
                    "refiners": ["placeholder", "egoexomocap"],
                    "egoexomocap": {"url": egoexo.url, "timeout": 5.0, "reselect": {"enabled": True}},
                    "record": {"enabled": True, "dir": str(d / "rec")},
                }))
                time.sleep(1.0)
                original = cv2.VideoCapture.read

                def slow_read(cap):
                    time.sleep(1 / 30)
                    return original(cap)

                cv2.VideoCapture.read = slow_read
                try:
                    code = app.main(["--config", str(config), "--camera", str(video), "--no-window", "--no-unity",
                                     "--shoot-at", "20"])
                finally:
                    cv2.VideoCapture.read = original
                self.assertEqual(code, 0)

                sessions = list((d / "rec").iterdir())
                self.assertEqual(len(sessions), 1)
                s = load_session(sessions[0])
                self.assertEqual(len(s.frames), 45)
                self.assertEqual(sum(1 for _ in s.video_frames()), 45)
                self.assertGreater(len(s.heads["A"]), 10)
                self.assertEqual(s.meta["image_size"], [640, 480])
                kinds = [e["type"] for e in s.events]
                self.assertIn("shot", kinds)
                self.assertIn("target", kinds)  # the manual shot moved on to pose2
                self.assertIn("refine", kinds)
                self.assertEqual(s.frame_index(s.shots()[0]["frame_time"]), 19)
                # The fake server answers head-only ("ego"): reselection is skipped, the shot stays.
                self.assertTrue(egoexo.requests[0].get("all_frames"))

                labels = d / "labels.csv"
                labels.write_text(f"session,pose,labeller,start,hold,end\n{sessions[0].name},pose1,kim,5,20,40\n",
                                  encoding="utf-8")
                code = replay_eval.main([str(sessions[0]), "--labels", str(labels), "--out", str(d / "eval"),
                                         "--templates", str(d / "templates")])
                self.assertEqual(code, 0)  # nobody in the blank video: every strategy falls back
                for name in ("attempts.csv", "summary.csv", "cdf.png", "agreement.txt"):
                    self.assertTrue((d / "eval" / name).exists(), name)
        finally:
            egoexo.close()
            quest.stop.set()
            relay.close()


class MakeTemplate3dTests(unittest.TestCase):
    def test_shot_window_becomes_the_template_and_the_old_one_is_backed_up(self):
        from photobooth import make_template3d
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shot = d / "shot_1_P0"
            shot.mkdir()
            (shot / "shot.json").write_text(json.dumps({"target": "manual:pose3", "camera": None}), encoding="utf-8")
            frames = [smpl_like(t_pose())] * 96
            frames[82] = smpl_like(arms_up())
            (shot / "window_egoexomocap_A.json").write_text(json.dumps({
                "slot": "A", "mode": "ego+exo", "names": SMPL_LIKE, "frame": 86,
                "window": {"times": [i / 30 for i in range(96)], "positions": frames}}), encoding="utf-8")
            templates = d / "templates"
            self.assertEqual(make_template3d.main([str(shot), "--templates", str(templates), "--offset", "-4"]), 0)
            saved = json.loads((templates / "pose3.3d.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["source"], "egoexomocap")
            self.assertAlmostEqual(similarity_3d(saved, SMPL_LIKE, smpl_like(arms_up())), 1.0)
            self.assertEqual(make_template3d.main([str(shot), "--templates", str(templates)]), 0)
            self.assertEqual(len(list((templates / "backup").iterdir())), 1)
            with self.assertRaises(ValueError):
                make_template3d.main([str(shot), "--templates", str(templates), "--offset", "20"])
