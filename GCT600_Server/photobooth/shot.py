"""One photo-booth shot: the raw webcam frame, MediaPipe people, Quest head windows, and results."""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .skeleton import IDX, MP_NAMES


@dataclass
class DetectedPerson:
    image: np.ndarray       # N x 3 normalised image landmarks (x, y in 0..1, z relative)
    world: np.ndarray       # N x 3 MediaPipe world landmarks, metres, hip-centred, camera axes (y down)
    visibility: np.ndarray  # N

    @classmethod
    def from_mediapipe(cls, image_landmarks, world_landmarks):
        image = np.array([[lm.x, lm.y, lm.z] for lm in image_landmarks], float)
        world = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks], float)
        vis = np.array([getattr(lm, "visibility", 1.0) or 0.0 for lm in image_landmarks], float)
        return cls(image, world, vis)

    def to_dict(self):
        return {"image": np.round(self.image, 5).tolist(), "world": np.round(self.world, 5).tolist(),
                "visibility": np.round(self.visibility, 3).tolist()}

    def torso_pixels(self, width, height):
        """Shoulder-centre to hip-centre length in pixels: larger means closer to the camera."""
        px = self.image[:, :2] * (width, height)
        shoulders = (px[IDX["left_shoulder"]] + px[IDX["right_shoulder"]]) * 0.5
        hips = (px[IDX["left_hip"]] + px[IDX["right_hip"]]) * 0.5
        return float(np.linalg.norm(shoulders - hips))

    def centre_x(self):
        return float((self.image[IDX["left_hip"], 0] + self.image[IDX["right_hip"], 0]) * 0.5)


def select_people(people, keep, width, height):
    """Indices of the `keep` people nearest the camera (largest torso in the image), ordered left to right.

    MediaPipe returns people in no fixed order and may fill its slots with passers-by in the background,
    so the app detects a few more than it needs and keeps the people standing in front of the camera.
    Left-to-right order keeps each person's index (colour, Unity pose_index 0) stable while nobody swaps places."""
    nearest = sorted(range(len(people)), key=lambda i: people[i].torso_pixels(width, height), reverse=True)[:keep]
    return sorted(nearest, key=lambda i: people[i].centre_x())


def position_ids(people):
    """An id per person from where they stand in the camera image: "P0" on the left, "P1" on the right.

    people must be ordered left to right (select_people). Two people get P0 and P1 by order; one person
    gets the id of the image half they stand in, so they keep it when the other steps out of view."""
    if len(people) == 1:
        return ["P0" if people[0].centre_x() < 0.5 else "P1"]
    return [f"P{i}" for i in range(len(people))]


@dataclass
class Shot:
    session: str
    index: int              # 0-based shot number in the session
    total: int
    target: str             # template name, or "manual"
    score: float
    frame_rgb: np.ndarray
    frame_time: float       # time.time() right after the frame was read
    people: list            # DetectedPerson
    matched: list = None    # detected indices matched to the template's people, in template order
    quest: dict = field(default_factory=dict)  # slot -> {"channel", "clock_offset", "samples"}
    camera: object = None   # CameraModel
    directory: Path = None
    labels: list = None     # an id per person ("P0"/"P1" by position), used when no Quest is matched
    clip: list = None       # (time, frame_bgr, people) around the shot (clip.FrameBuffer), not saved
    notes: dict = None      # extra fields for shot.json (e.g. the candidate frame after reselection)

    @property
    def size(self):
        h, w = self.frame_rgb.shape[:2]
        return w, h

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.directory / "image.png"), cv2.cvtColor(self.frame_rgb, cv2.COLOR_RGB2BGR))
        info = {
            "session": self.session, "shot": self.index, "total": self.total,
            "target": self.target, "score": self.score,
            "frame_time": self.frame_time, "saved_time": time.time(),
            "image": "image.png", "image_size": list(self.size),
            "landmark_names": MP_NAMES,
            "people": [p.to_dict() for p in self.people], "matched": self.matched, "labels": self.labels,
            "quest": self.quest,
            "camera": self.camera.to_dict() if self.camera is not None else None,
        }
        if self.notes:
            info.update(self.notes)
        (self.directory / "shot.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    def save_result(self, result):
        path = self.directory / f"result_{result['stage']}_{result['refiner']}.json"
        path.write_text(json.dumps(result, indent=1), encoding="utf-8")
        return path
