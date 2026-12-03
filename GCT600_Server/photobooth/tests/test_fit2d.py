"""photobooth/fit2d.py: a body whose kicking leg the model left hanging is put back on the 2D keypoints.

    cd GCT600_Server
    python -m unittest photobooth.tests.test_fit2d
"""

import unittest

import numpy as np

from photobooth.camera import CameraModel
from photobooth.fit2d import fit_to_keypoints
from photobooth.refiners import EgoExoMoCapRefiner
from photobooth.shot import Shot
from photobooth.tests.fakes import person, t_pose

KEYPOINT_NAMES = ["head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                  "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]


def body(kick):
    """Reference-space joints (Unity axes) of a person facing the camera (which looks along +z from z = -3.5);
    kick=True: the right leg (on the camera's left) raised sideways to hip height."""
    j = {
        "pelvis": (0, 1.0, 0), "left_hip": (0.1, 0.95, 0), "right_hip": (-0.1, 0.95, 0),
        "spine1": (0, 1.1, 0), "spine2": (0, 1.25, 0), "spine3": (0, 1.35, 0), "neck": (0, 1.5, 0),
        "head": (0, 1.65, 0), "left_collar": (0.08, 1.45, 0), "right_collar": (-0.08, 1.45, 0),
        "left_shoulder": (0.18, 1.45, 0), "right_shoulder": (-0.18, 1.45, 0),
        "left_elbow": (0.2, 1.17, 0), "right_elbow": (-0.2, 1.17, 0),
        "left_wrist": (0.2, 0.92, -0.05), "right_wrist": (-0.2, 0.92, -0.05),
        "left_knee": (0.1, 0.52, 0), "left_ankle": (0.1, 0.1, 0), "left_foot": (0.1, 0.02, -0.12),
    }
    if kick:
        j.update({"right_knee": (-0.53, 0.97, 0.03), "right_ankle": (-0.95, 1.0, 0.06), "right_foot": (-1.05, 1.02, 0.0)})
    else:  # what the model returned: the leg ~45 degrees down
        j.update({"right_knee": (-0.4, 0.66, 0.05), "right_ankle": (-0.7, 0.37, 0.1), "right_foot": (-0.78, 0.3, 0.05)})
    names = list(j)
    return names, np.array([j[n] for n in names], float)


class FitTest(unittest.TestCase):
    def setUp(self):
        self.cam = CameraModel.from_fov(1280, 720, 60.0, position=(0, 1.2, -3.5))
        self.names, self.truth = body(kick=True)
        _, self.model = body(kick=False)
        i = {n: k for k, n in enumerate(self.names)}
        self.kp = np.array([self.cam.project(self.truth[i[n]]) for n in KEYPOINT_NAMES])
        # MediaPipe world landmarks (hip-centred, camera axes, y down): only the depths (z) are used.
        self.mp = np.zeros((33, 3))
        for n, m in {"left_hip": 23, "right_hip": 24, "right_knee": 26, "right_ankle": 28, "left_knee": 25,
                     "left_ankle": 27, "left_shoulder": 11, "right_shoulder": 12}.items():
            self.mp[m, 2] = self.truth[i[n], 2]

    def test_leg_back_on_the_keypoints(self):
        new, info = fit_to_keypoints(self.names, self.model, KEYPOINT_NAMES, self.kp, np.ones(13), self.cam, self.mp)
        i = {n: k for k, n in enumerate(self.names)}
        self.assertGreater(info["error_before_px"], 15)  # mean over 13 keypoints; only the leg is off
        self.assertLess(info["error_after_px"], 3)
        ankle = new[i["right_ankle"]]
        self.assertLess(np.linalg.norm(ankle - self.truth[i["right_ankle"]]), 0.1)
        # Bone lengths of the model's skeleton are kept.
        for a, b in (("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("left_hip", "left_knee")):
            self.assertAlmostEqual(np.linalg.norm(new[i[a]] - new[i[b]]),
                                   np.linalg.norm(self.model[i[a]] - self.model[i[b]]), places=2)
        # The head stays where the Quest put it; the foot follows the shin.
        np.testing.assert_allclose(new[i["head"]], self.model[i["head"]])
        self.assertGreater(new[i["right_foot"], 1], 0.8)

    def test_low_score_keypoints_keep_the_model(self):
        scores = np.ones(13)
        scores[KEYPOINT_NAMES.index("right_knee")] = scores[KEYPOINT_NAMES.index("right_ankle")] = 0.05
        new, info = fit_to_keypoints(self.names, self.model, KEYPOINT_NAMES, self.kp, scores, self.cam, self.mp)
        i = {n: k for k, n in enumerate(self.names)}
        self.assertNotIn("right_ankle", info["moved"])
        shin = self.model[i["right_ankle"]] - self.model[i["right_knee"]]
        np.testing.assert_allclose(new[i["right_ankle"]] - new[i["right_knee"]], shin, atol=1e-6)

    def test_without_mediapipe_depths(self):
        new, info = fit_to_keypoints(self.names, self.model, KEYPOINT_NAMES, self.kp, np.ones(13), self.cam, None)
        self.assertEqual(info["depth_hint"], "egoexomocap")
        self.assertLess(info["error_after_px"], 3)



class FakeServer(EgoExoMoCapRefiner):
    def __init__(self, answer, **kwargs):
        super().__init__(send_frames=False, reselect={"enabled": True}, **kwargs)
        self.answer = answer

    def _post(self, request):
        return self.answer


class RefinerFitTest(FitTest):
    def refine(self, target, **kwargs):
        answer = {"ok": True, "mode": "ego+exo", "names": self.names, "positions": self.model.reshape(-1).tolist(),
                  "bones": [["right_hip", "right_knee"], ["right_knee", "right_ankle"]], "frame": 0,
                  "keypoint_names": KEYPOINT_NAMES,
                  "keypoints_2d": [{"xy": self.kp.tolist(), "score": [1.0] * 13}]}
        self.cam.pose_calibrated = True
        quest = {"A": {"samples": [{"pc_time": 1.0, "quest_time_on_pc": None, "position": [0, 1.65, 0],
                                    "rotation": [0, 0, 0, 1]}]}, "B": {"samples": []}}
        shot = Shot("s", 2, 4, target, 0.8, np.zeros((720, 1280, 3), np.uint8), 1.0, [person(t_pose())], [0],
                    quest=quest, camera=self.cam, labels=["P0"])
        return FakeServer(answer, **kwargs).refine(shot)

    def test_kick_targets_are_fitted(self):
        result = self.refine("side_kick", fit_2d_targets=["side_kick"])
        p = result["people"][0]
        self.assertEqual(p["anchor"], "egoexomocap-ego+exo+fit2d")
        self.assertLess(result["fit2d"][0]["error_after_px"], 3)
        ankle = np.array(p["positions"]).reshape(-1, 3)[self.names.index("right_ankle")]
        self.assertGreater(ankle[1], 0.85)
        self.assertNotIn("reselect", result)  # the booth's own shot frame is kept

    def test_other_targets_keep_the_model(self):
        result = self.refine("punch", fit_2d_targets=["side_kick"])
        self.assertEqual(result["people"][0]["anchor"], "egoexomocap-ego+exo")
        self.assertNotIn("fit2d", result)


if __name__ == "__main__":
    unittest.main()
