"""Booth webcam model: intrinsics, and the camera pose in the shared reference space.

Reference space = the space the Quest senders use (TaekwonQuestSlot.referenceSpace), with Unity axes
(x right, y up, z forward, metres). The camera looks along its own +z with +y up.
OpenCV pixel rays use x right, y down, z forward; cam_to_unity / unity_to_cam flip y between the two.
"""

import json
import math
from pathlib import Path

import numpy as np


def quat_to_matrix(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-9:
        raise ValueError("Zero quaternion")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


FLIP_Y = np.diag([1.0, -1.0, 1.0])


class CameraModel:
    def __init__(self, width, height, fx, fy, cx, cy, dist=None, position=(0, 0, 0), rotation=(0, 0, 0, 1),
                 source="default", pose_calibrated=False, latency=0.0):
        self.width, self.height = int(width), int(height)
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.dist = list(dist) if dist else []
        self.position = np.asarray(position, dtype=float)
        self.rotation = tuple(float(v) for v in rotation)
        self.R = quat_to_matrix(self.rotation)  # camera (Unity axes) -> reference
        self.source = source
        # True once camera.json's position/rotation were measured in the reference space (not the default origin).
        self.pose_calibrated = bool(pose_calibrated)
        # Seconds between what a frame shows and when cap.read() returns it (calibrate_pose fits it).
        self.latency = float(latency)

    @classmethod
    def from_fov(cls, width, height, hfov_deg=60.0, **kwargs):
        fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        return cls(width, height, fx, fx, width / 2, height / 2, **kwargs)

    @classmethod
    def load(cls, path, width, height):
        """Reads camera.json. Intrinsics are rescaled when the stream size differs from the calibrated size.
        A missing file gives a 60 degree guess at the reference origin (marked source='default')."""
        path = Path(path)
        if not path.exists():
            return cls.from_fov(width, height, source=f"default (no {path.name})")
        data = json.loads(path.read_text(encoding="utf-8"))
        pose = {"position": data.get("position", [0, 0, 0]), "rotation": data.get("rotation", [0, 0, 0, 1]),
                "pose_calibrated": bool(data.get("pose_calibrated", False)),
                "latency": float(data.get("camera_latency_s", 0.0))}
        if data.get("fx") is None:
            return cls.from_fov(width, height, data.get("hfov_deg", 60.0), source=str(path), **pose)
        cw, ch = data.get("width", width), data.get("height", height)
        if abs(width / height - cw / ch) > 0.01:
            # Another aspect ratio: a webcam's 4:3 mode is a centred crop of its 16:9 sensor at full height (and the
            # other way round), so scale by the height and keep the centre. Recalibrate at the new size to be exact.
            s = height / ch
            return cls(width, height, data["fx"] * s, data["fy"] * s, (data["cx"] - cw / 2) * s + width / 2,
                       data["cy"] * s, data.get("dist"),
                       source=f"{path} ({cw}x{ch} calibration, centre-crop rescaled to {width}x{height})", **pose)
        sx = width / cw
        sy = height / ch
        return cls(width, height, data["fx"] * sx, data["fy"] * sy, data["cx"] * sx, data["cy"] * sy,
                   data.get("dist"), source=str(path), **pose)

    def to_dict(self):
        return {
            "width": self.width, "height": self.height,
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy, "dist": self.dist,
            "position": self.position.tolist(), "rotation": list(self.rotation),
            "axes": "reference: Unity (x right, y up, z forward); pixels: OpenCV (x right, y down)",
            "source": self.source, "calibrated": self.pose_calibrated, "latency": self.latency,
        }

    def camera_to_reference(self, points_cam_unity):
        """N x 3 points in the camera frame (Unity axes) -> reference space."""
        return np.asarray(points_cam_unity, float) @ self.R.T + self.position

    def reference_to_camera(self, points_ref):
        return (np.asarray(points_ref, float) - self.position) @ self.R

    def pixel_ray(self, u, v):
        """Unit-depth ray through pixel (u, v), camera frame with Unity axes (lens distortion ignored)."""
        return FLIP_Y @ np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])

    def project(self, point_ref):
        """Reference-space point -> pixel (u, v), or None when it is behind the camera."""
        x, y, z = FLIP_Y @ self.reference_to_camera(np.asarray(point_ref, float)[None])[0]
        if z < 0.05:
            return None
        return np.array([self.fx * x / z + self.cx, self.fy * y / z + self.cy])
