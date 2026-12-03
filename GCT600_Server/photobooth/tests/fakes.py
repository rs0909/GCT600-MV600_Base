"""Synthetic MediaPipe people for tests."""

import numpy as np

from photobooth.shot import DetectedPerson
from photobooth.skeleton import IDX, MP_NAMES

# MediaPipe world axes: x right (image), y down, z away from the camera; hip-centred, metres.
BASE = {
    "nose": (0, -0.60, -0.05), "left_eye": (0.03, -0.63, -0.04), "right_eye": (-0.03, -0.63, -0.04),
    "left_ear": (0.07, -0.61, 0), "right_ear": (-0.07, -0.61, 0),
    "left_shoulder": (0.18, -0.45, 0), "right_shoulder": (-0.18, -0.45, 0),
    "left_elbow": (0.45, -0.45, 0), "right_elbow": (-0.45, -0.45, 0),
    "left_wrist": (0.70, -0.45, 0), "right_wrist": (-0.70, -0.45, 0),
    "left_hip": (0.10, 0, 0), "right_hip": (-0.10, 0, 0),
    "left_knee": (0.10, 0.45, 0), "right_knee": (-0.10, 0.45, 0),
    "left_ankle": (0.10, 0.90, 0), "right_ankle": (-0.10, 0.90, 0),
    "left_foot_index": (0.10, 0.95, -0.1), "right_foot_index": (-0.10, 0.95, -0.1),
}


def t_pose(**overrides):
    world = np.zeros((len(MP_NAMES), 3))
    for name, p in {**BASE, **overrides}.items():
        world[IDX[name]] = p
    return world


def arms_up():
    return t_pose(left_elbow=(0.2, -0.75, 0), left_wrist=(0.2, -1.0, 0),
                  right_elbow=(-0.2, -0.75, 0), right_wrist=(-0.2, -1.0, 0))


def person(world, center_px=(320, 240), size=(640, 480), px_per_m=200.0):
    """DetectedPerson whose image landmarks are a scaled orthographic view of `world` around center_px."""
    w, h = size
    image = np.zeros_like(world)
    image[:, 0] = (center_px[0] + world[:, 0] * px_per_m) / w
    image[:, 1] = (center_px[1] + world[:, 1] * px_per_m) / h
    return DetectedPerson(image, world.copy(), np.ones(len(world)))
