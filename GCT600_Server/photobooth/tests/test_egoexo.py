"""EgoExoMoCap input / output conversions (egoexo.convert). No torch needed.

    cd GCT600_Server
    python -m unittest discover -s photobooth/tests -t .
"""

import math
import unittest

import numpy as np

from egoexo import convert
from photobooth.camera import CameraModel
from photobooth.clip import FrameBuffer, track
from photobooth.refiners import EgoExoMoCapRefiner
from photobooth.shot import Shot
from photobooth.tests.fakes import person, t_pose


def yaw(degrees):
    """Unity quaternion turning the head about the up axis (positive = towards the right, Unity convention)."""
    h = math.radians(degrees) / 2
    return [0.0, math.sin(h), 0.0, math.cos(h)]


class HeadFrameTests(unittest.TestCase):
    def test_upright_head_has_smpl_axes_in_a_z_up_world(self):
        pos, R = convert.head_joint_poses([[0.0, 1.6, 0.0]], [[0, 0, 0, 1]], eye_to_head=(0, 0, 0))
        left, up, fwd = R[0][:, 0], R[0][:, 1], R[0][:, 2]
        np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)    # reference y (up) is world z
        np.testing.assert_allclose(fwd, [0, 1, 0], atol=1e-9)   # reference z (forward) is world y
        np.testing.assert_allclose(left, [-1, 0, 0], atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(R[0]), 1.0)
        np.testing.assert_allclose(pos[0], [0, 0, 1.6])

    def test_turned_head_stays_a_rotation_and_the_offset_follows_it(self):
        pos, R = convert.head_joint_poses([[1.0, 1.7, 2.0]], [yaw(90)], eye_to_head=(0, -0.1, -0.1))
        fwd = R[0][:, 2]
        np.testing.assert_allclose(fwd, [1, 0, 0], atol=1e-9)   # Unity +90 deg yaw faces reference +x
        np.testing.assert_allclose(np.cross(R[0][:, 0], R[0][:, 1]), fwd, atol=1e-9)
        # 10 cm down and 10 cm behind the eyes.
        np.testing.assert_allclose(pos[0], [1.0 - 0.1, 2.0, 1.7 - 0.1], atol=1e-9)

    def test_round_trip_between_reference_and_world(self):
        p = np.array([[0.3, 1.2, -0.7]])
        np.testing.assert_allclose(convert.to_reference(convert.to_world(p)), p)


class ResampleTests(unittest.TestCase):
    def samples(self):
        return [{"pc_time": 10.0, "quest_time_on_pc": None, "position": [0, 1.5, 0], "rotation": [0, 0, 0, 1]},
                {"pc_time": 10.1, "quest_time_on_pc": None, "position": [0.1, 1.5, 0], "rotation": [0, 0, 0, -1]}]

    def test_positions_interpolate_and_quaternion_sign_flips_do_not_matter(self):
        pos, quat = convert.resample_heads(self.samples(), [9.9, 10.05, 10.2])
        np.testing.assert_allclose(pos[:, 0], [0.0, 0.05, 0.1])  # held at both ends
        np.testing.assert_allclose(np.abs(quat[:, 3]), 1.0)      # -q is q: no collapse through zero

    def test_window_ends_after_the_shot(self):
        times, k = convert.window_times(100.0, 0.3)
        self.assertEqual(len(times), convert.WINDOW)
        self.assertEqual(k, convert.WINDOW - 1 - 9)
        self.assertAlmostEqual(times[k], 100.0)
        self.assertAlmostEqual(times[-1], 100.3)

    def test_floor_normalisation_measures_from_the_feet(self):
        out = convert.floor_normalised([[0, 0, 1.7]], floor_z=0.1, feet_height=0.05)
        self.assertAlmostEqual(out[0, 2], 1.55)


class CameraTests(unittest.TestCase):
    def test_unrotated_camera_looks_along_reference_forward(self):
        R, p = convert.camera_world_pose({"rotation": [0, 0, 0, 1], "position": [0, 1.2, -3]})
        np.testing.assert_allclose(R @ [0, 0, 1], [0, 1, 0], atol=1e-9)   # optical axis -> world forward
        np.testing.assert_allclose(R @ [0, 1, 0], [0, 0, -1], atol=1e-9)  # image down -> world down
        self.assertAlmostEqual(np.linalg.det(R), 1.0)
        np.testing.assert_allclose(p, [0, -3, 1.2])

    def test_a_world_point_projects_where_the_ray_points(self):
        camera = {"rotation": yaw(30), "position": [0.5, 1.0, -2.0], "fx": 500, "fy": 500, "cx": 320, "cy": 240}
        R, p = convert.camera_world_pose(camera)
        point = p + R @ np.array([0.2, -0.1, 2.5])                     # in front of the camera
        cam = R.T @ (point - p)
        uv = convert.camera_matrix(camera) @ (cam / cam[2])
        ray = np.linalg.inv(convert.camera_matrix(camera)) @ uv * cam[2]
        np.testing.assert_allclose(p + R @ ray, point, atol=1e-9)


class CropTests(unittest.TestCase):
    def test_boxes_and_padded_square_crop(self):
        lm = np.zeros((33, 3))
        lm[:, 0] = np.linspace(0.4, 0.6, 33)
        lm[:, 1] = np.linspace(0.02, 0.98, 33)  # taller than the frame with the padding
        rect, square = convert.person_boxes(lm, np.ones(33), 640, 480)
        self.assertLess(rect[0], 0.4 * 640)
        self.assertAlmostEqual(square[2] - square[0], square[3] - square[1])
        crop = convert.square_crop(np.full((480, 640, 3), 255, np.uint8), square)
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertEqual(crop[0, 0, 0], 0)  # the square reaches above the image: zero padding
        self.assertIsNone(convert.person_boxes(lm, np.zeros(33), 640, 480))

    def test_output_names_cover_what_unitys_humanoid_poser_needs(self):
        for name in ("left_shoulder", "right_elbow", "left_wrist", "right_hip", "left_knee", "right_ankle",
                     "left_ear", "right_ear"):
            self.assertIn(name, convert.OUTPUT_NAMES)
        self.assertEqual(len(convert.SMPL_PARENTS), len(convert.SMPL_JOINTS))


class ClipTests(unittest.TestCase):
    def test_buffer_keeps_the_last_seconds(self):
        buffer = FrameBuffer(seconds=1.05)
        for i in range(30):
            buffer.add(i * 0.1, None, [])
        self.assertEqual([round(t, 1) for t, _, _ in buffer.window(1.5, 2.4)], [1.9, 2.0, 2.1, 2.2, 2.3])
        self.assertEqual(len(buffer.window(0, 10)), 11)

    def test_track_follows_the_person_and_not_the_neighbour(self):
        frames = []
        for i in range(20):  # P walks right from x=200, a neighbour stands at x=450
            frames.append((i / 30, None, [person(t_pose(), center_px=(200 + 5 * i, 240)),
                                          person(t_pose(), center_px=(450, 240))]))
        tracked = track(frames, shot_time=10 / 30, person=frames[10][2][0])
        xs = [round(p.centre_x() * 640) for p in tracked]
        self.assertEqual(xs, [200 + 5 * i for i in range(20)])


def shot_with(people, labels, quest_slots, calibrated=False):
    camera = CameraModel(640, 480, 500, 500, 320, 240, pose_calibrated=calibrated)
    quest = {slot: {"samples": [{"pc_time": 1.0, "quest_time_on_pc": None, "position": [0, 1.6, 2],
                                 "rotation": [0, 0, 0, 1]}] if slot in quest_slots else []} for slot in ("A", "B")}
    return Shot("s", 0, 4, "pose1", 0.9, np.zeros((480, 640, 3), np.uint8), 1.0, people, [0],
                quest=quest, camera=camera, labels=labels)


class PairingTests(unittest.TestCase):
    def pairs(self, shot):
        return EgoExoMoCapRefiner()._pairs(shot, {k: v["samples"] for k, v in shot.quest.items() if v["samples"]})

    def test_one_quest_and_a_one_person_shot_go_together(self):
        self.assertEqual(self.pairs(shot_with([person(t_pose())], ["P1"], ["A"])), [(0, "A", "P1")])

    def test_one_quest_and_two_people_is_head_only(self):
        shot = shot_with([person(t_pose()), person(t_pose())], ["P0", "P1"], ["B"])
        self.assertEqual(self.pairs(shot), [(None, "B", "B")])

    def test_two_quests_without_calibration_use_label_slots(self):
        shot = shot_with([person(t_pose())], ["P1"], ["A", "B"])
        self.assertEqual(self.pairs(shot), [(0, "B", "P1")])

    def test_no_frames_are_sent_without_a_calibrated_camera(self):
        shot = shot_with([person(t_pose())], ["P0"], ["A"])
        shot.clip = [(1.0, np.zeros((480, 640, 3), np.uint8), shot.people)]
        self.assertEqual(EgoExoMoCapRefiner()._frames(shot, 0), [])
        shot.camera.pose_calibrated = True
        frames = EgoExoMoCapRefiner()._frames(shot, 0)
        self.assertEqual(len(frames), 1)
        self.assertEqual(len(frames[0]["landmarks"]), 33)


class CameraPoseCalibrationTests(unittest.TestCase):
    def test_pose_is_recovered_from_quest_heads_and_their_pixels(self):
        from photobooth.calibrate_pose import solve_camera_pose
        truth = CameraModel(640, 480, 520, 520, 320, 240, position=(0.4, 1.3, -2.5), rotation=yaw(20),
                            pose_calibrated=True)
        rng = np.random.default_rng(0)
        heads = np.stack([rng.uniform(-1.2, 1.2, 200), rng.uniform(1.0, 1.8, 200), rng.uniform(0.5, 2.5, 200)], -1)
        heads = heads @ np.array([[np.cos(0.35), 0, np.sin(0.35)], [0, 1, 0], [-np.sin(0.35), 0, np.cos(0.35)]]).T
        heads += truth.position
        pixels = np.array([truth.project(h) for h in heads])
        pixels += rng.normal(0, 1.0, pixels.shape)        # MediaPipe jitter
        pixels[:15] += 80                                 # a few bad detections
        K = np.array([[520, 0, 320], [0, 520, 240], [0, 0, 1.0]])
        position, rotation, inliers, rms = solve_camera_pose(heads, pixels, K)
        np.testing.assert_allclose(position, truth.position, atol=0.03)
        R = CameraModel(640, 480, 520, 520, 320, 240, rotation=rotation).R
        np.testing.assert_allclose(R, truth.R, atol=0.01)
        self.assertLess(rms, 3.0)
        self.assertFalse(inliers[:15].any())

    def test_field_of_view_is_fitted_when_not_measured(self):
        from photobooth.calibrate_pose import solve_pairs
        truth = CameraModel.from_fov(640, 480, 72.0, position=(0.2, 1.8, 0.5), rotation=yaw(180),
                                     pose_calibrated=True)
        rng = np.random.default_rng(1)
        # A smooth walk sampled at 30 Hz; the webcam shows it 0.2 s late (frames read at 7 Hz).
        head_times = np.arange(0, 25, 1 / 30)
        walk = np.stack([np.sin(head_times * 0.9), 1.35 + 0.3 * np.sin(head_times * 0.4),
                         -2.3 + 1.1 * np.sin(head_times * 0.55 + 1)], -1)
        rotations = np.tile([0.0, 0.0, 0.0, 1.0], (len(head_times), 1))  # facing +z, away from the camera
        from photobooth.calibrate_pose import ear_points
        ears = ear_points(walk, rotations)
        times = np.arange(0.5, 25, 1 / 7)
        shown = np.stack([np.interp(times - 0.2, head_times, ears[:, k]) for k in range(3)], -1)
        pixels = np.array([truth.project(h) for h in shown]) + rng.normal(0, 1.5, (len(times), 2))
        run = {"times": times, "pixels": pixels, "width": 640, "height": 480, "head_times": head_times,
               "head_positions": walk, "head_rotations": rotations}
        guess = {"width": 640, "height": 480, "fx": 554.3, "fy": 554.3, "cx": 320, "cy": 240}  # 60 deg, no rms_px
        result, summary = solve_pairs(run, guess)
        self.assertAlmostEqual(result["camera_latency_s"], 0.2, delta=0.02)
        self.assertAlmostEqual(result["hfov_deg_fitted"], 72.0, delta=3.0)
        np.testing.assert_allclose(result["position"], truth.position, atol=0.1)
        fitted = CameraModel(640, 480, result["fx"], result["fy"], 320, 240, rotation=result["rotation"])
        np.testing.assert_allclose(fitted.R, truth.R, atol=0.03)
        self.assertIn("(fitted)", summary)


if __name__ == "__main__":
    unittest.main()
