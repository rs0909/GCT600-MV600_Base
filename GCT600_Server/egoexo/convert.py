"""Booth data <-> EgoExoMoCap model inputs and outputs. numpy only (runs in both conda envs).

Spaces
  reference (Unity): the Quest senders' space, x right, y up, z forward, metres, left-handed; floor at y = floor_y.
  model world: right-handed, z up (Nymeria / EgoExoMoCap). world = P @ reference with P swapping y and z.

Head input
  The booth uses the head-only model trained on synthetic FK heads (options/*syn_tracker_1pt.yaml): the
  head pose is the SMPL-H head joint (15), whose axes are the body's left, up and forward. The Quest centre-eye
  pose is turned into that frame and moved from the eyes to the head joint (eye_to_head, in left/up/forward).
"""

import numpy as np

FPS = 30.0
WINDOW = 96  # frames per model window (options: window_size)

# reference (x, y, z) <-> world (x, z, y). Self-inverse, det -1 (it also flips handedness).
P = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

# SMPL-H body joints (22) and their parents.
SMPL_JOINTS = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
    "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# Face points from SMPL vertices (same ids in SMPL-H), so Unity's poser finds its MediaPipe names (mid_ear ...).
FACE_VERTICES = {"nose": 332, "left_eye": 2800, "right_eye": 6260, "left_ear": 583, "right_ear": 4071}
OUTPUT_NAMES = SMPL_JOINTS + list(FACE_VERTICES)
OUTPUT_BONES = ([(SMPL_JOINTS[p], SMPL_JOINTS[c]) for c, p in enumerate(SMPL_PARENTS) if p >= 0] +
                [("left_ear", "left_eye"), ("left_eye", "nose"), ("nose", "right_eye"), ("right_eye", "right_ear")])


def quat_to_matrix(q):
    """(..., 4) x, y, z, w -> (..., 3, 3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def to_world(points_ref):
    return np.asarray(points_ref, float) @ P.T


def to_reference(points_world):
    return np.asarray(points_world, float) @ P.T


def sample_time(sample):
    """PC-clock time of a Quest head sample (relay_link.HeadSample.to_dict)."""
    t = sample.get("quest_time_on_pc")
    return float(t if t is not None else sample["pc_time"])


def resample_heads(samples, times):
    """Quest head samples -> positions (T, 3) and unit quaternions (T, 4) at `times` (PC clock).

    Linear interpolation (normalised for the quaternions, hemisphere-aligned first); times outside the
    samples hold the first / last sample. Raises ValueError without samples."""
    if not samples:
        raise ValueError("no Quest head samples")
    samples = sorted(samples, key=sample_time)
    t = np.array([sample_time(s) for s in samples])
    pos = np.array([s["position"] for s in samples], float)
    quat = np.array([s["rotation"] for s in samples], float)
    for i in range(1, len(quat)):  # q and -q are the same rotation: keep neighbours on one side
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] = -quat[i]
    times = np.asarray(times, float)
    out_pos = np.stack([np.interp(times, t, pos[:, k]) for k in range(3)], -1)
    out_quat = np.stack([np.interp(times, t, quat[:, k]) for k in range(4)], -1)
    return out_pos, out_quat / np.linalg.norm(out_quat, axis=-1, keepdims=True)


def head_joint_poses(positions_ref, quats_ref, eye_to_head=(0.0, -0.08, -0.08)):
    """Quest centre-eye poses (reference space) -> SMPL head-joint poses in the model world.

    Returns pos (T, 3) and R (T, 3, 3) whose columns are the head's left, up and forward axes (z-up world).
    eye_to_head: offset from the eyes to the head joint in (left, up, forward) metres."""
    R_ref = quat_to_matrix(quats_ref)                     # columns: right, up, forward (reference axes)
    right, up, fwd = (R_ref[..., :, k] @ P.T for k in range(3))
    R = np.stack([-right, up, fwd], axis=-1)              # left, up, forward in the world (det +1)
    pos = to_world(positions_ref) + np.einsum("tij,j->ti", R, np.asarray(eye_to_head, float))
    return pos, R


def window_times(shot_time, after_seconds, fps=FPS, window=WINDOW):
    """The model window's frame times: `window` frames at `fps` ending `after_seconds` after the shot, and the
    index of the frame closest to the shot."""
    after = int(round(after_seconds * fps))
    times = shot_time + (np.arange(window) - (window - 1 - after)) / fps
    return times, window - 1 - after


def floor_normalised(head_pos_world, floor_z, feet_height=0.05):
    """Head heights as the model saw them in training: relative to the lowest foot joint of the window, which
    stands about feet_height above the floor."""
    out = np.array(head_pos_world, float, copy=True)
    out[..., 2] -= floor_z + feet_height
    return out


def camera_world_pose(camera):
    """Booth camera (photobooth.camera.CameraModel.to_dict) -> R_world_cam (OpenCV camera axes: x right, y down,
    z forward) and the camera position in the world."""
    R_ref_cam_unity = quat_to_matrix(camera["rotation"])          # camera (Unity axes) -> reference
    flip_y = np.diag([1.0, -1.0, 1.0])                            # OpenCV camera axes -> Unity camera axes
    return P @ R_ref_cam_unity @ flip_y, to_world(camera["position"])


def camera_matrix(camera):
    return np.array([[camera["fx"], 0.0, camera["cx"]], [0.0, camera["fy"], camera["cy"]], [0.0, 0.0, 1.0]])


def person_boxes(image_landmarks, visibility, width, height, pad_fraction=0.035, min_visible=5):
    """MediaPipe image landmarks (N x 3, normalised) -> tight padded box and square box (x0, y0, x1, y1 pixels),
    like the training data's projected-joint boxes (50 px pad on 1408 px images). None when too few joints show."""
    lm = np.asarray(image_landmarks, float)
    seen = (np.asarray(visibility, float) > 0.5) & (lm[:, 0] >= 0) & (lm[:, 0] <= 1) & (lm[:, 1] >= 0) & (lm[:, 1] <= 1)
    if seen.sum() < min_visible:
        return None
    px = lm[seen, :2] * (width, height)
    (x0, y0), (x1, y1) = px.min(axis=0), px.max(axis=0)
    pad = pad_fraction * max(width, height)
    rect = np.array([max(0, x0 - pad), max(0, y0 - pad), min(width - 1, x1 + pad), min(height - 1, y1 + pad)])
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 + pad
    if 2 * half <= width:
        cx = min(max(cx, half), width - half)
    if 2 * half <= height:
        cy = min(max(cy, half), height - half)
    return rect, np.array([cx - half, cy - half, cx + half, cy + half])


def square_crop(image, square):
    """Crop a square box that may reach outside the image, zero-padded (training: square_crop_padded)."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in square]
    out = np.zeros((max(1, y1 - y0), max(1, x1 - x0), 3), image.dtype)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    return out
