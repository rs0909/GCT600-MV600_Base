"""Fit an EgoExoMoCap body to the 2D keypoints the model was given (for poses it does not follow, e.g. high kicks).

EgoExoMoCap gets ViTPose's 13 keypoints of each camera frame but, for poses far from its training data (a side kick
at hip height), returns a body whose kicking leg hangs ~45 degrees lower than the picture shows (session
20261202_014317: ankle 276-307 px off at the shot, ~30 px before the kick). Here the shot frame's joints are put on
the camera rays through those keypoints instead:

- each arm and leg joint lies on its keypoint's ray, at the distance from its parent joint that EgoExoMoCap's
  skeleton has (bone lengths kept); of the two points on the ray at that distance, the one nearer the MediaPipe
  depth hint (MediaPipe world landmarks: how far each joint is in front of / behind the hips) is taken;
- the hips and shoulders are put on their rays at the hint depth (around EgoExoMoCap's hip depth), keeping the
  hip and shoulder widths;
- the head, face and everything anchored to the Quest stay as EgoExoMoCap placed them; the pelvis and spine follow
  the hips and shoulders, the feet keep their angle to the shin;
- keypoints below `min_score` keep EgoExoMoCap's joint.

Coordinates: positions in the Quest reference space (Unity axes), as the booth results; CameraModel converts.
"""
import numpy as np

# Keypoint name -> MediaPipe Pose landmark index (depth hints).
MP_INDEX = {"left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14, "left_wrist": 15,
            "right_wrist": 16, "left_hip": 23, "right_hip": 24, "left_knee": 25, "right_knee": 26,
            "left_ankle": 27, "right_ankle": 28}
CHAINS = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
          ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
          ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
          ("right_hip", "right_knee"), ("right_knee", "right_ankle")]


def _depth_on_ray(ray, parent, length, hint):
    """Depth s (camera z) with |s * ray - parent| = length, the root nearer `hint`; the closest point when the ray
    passes further than `length` from the parent."""
    a = float(ray @ ray)
    b = float(ray @ parent)
    c = float(parent @ parent) - length * length
    disc = b * b - a * c
    if disc <= 0:
        return b / a
    r = np.sqrt(disc)
    roots = [(b - r) / a, (b + r) / a]
    return min(roots, key=lambda s: abs(s - hint))


def _rotation_between(u, v):
    """3x3 rotation taking direction u to direction v."""
    u = u / (np.linalg.norm(u) + 1e-9)
    v = v / (np.linalg.norm(v) + 1e-9)
    axis = np.cross(u, v)
    s, c = np.linalg.norm(axis), float(u @ v)
    if s < 1e-8:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = axis / s
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def fit_to_keypoints(names, positions, keypoint_names, keypoints, scores, camera, mediapipe_world=None,
                     min_score=0.3):
    """(new positions N x 3, info dict). names/positions: the body joints (reference space); keypoints: 13 x 2
    pixels named keypoint_names; mediapipe_world: 33 x 3 MediaPipe world landmarks of the same frame or None."""
    old = np.asarray(positions, float).reshape(-1, 3)
    idx = {n: i for i, n in enumerate(names)}
    kp = {n: np.asarray(xy, float) for n, xy in zip(keypoint_names, keypoints)}
    sc = {n: float(s) for n, s in zip(keypoint_names, scores)}
    cam_old = camera.reference_to_camera(old)
    new_cam = cam_old.copy()

    hips = (cam_old[idx["left_hip"]] + cam_old[idx["right_hip"]]) / 2
    root_depth = float(hips[2])
    mp = None if mediapipe_world is None else np.asarray(mediapipe_world, float)
    mp_hips = None if mp is None else (mp[23] + mp[24]) / 2

    def hint(name):
        if mp is not None and name in MP_INDEX:
            return root_depth + float(mp[MP_INDEX[name], 2] - mp_hips[2])  # MediaPipe z: + = further away
        return float(cam_old[idx[name], 2])

    def usable(name):
        return name in kp and name in idx and sc.get(name, 0.0) >= min_score

    def ray(name):
        return camera.pixel_ray(*kp[name])

    moved = []
    # Hips and shoulders: the left one at its hint depth, the right one on its ray at EgoExoMoCap's hip / shoulder
    # width from it (or at its hint when the left keypoint is unusable).
    for left, right in (("left_hip", "right_hip"), ("left_shoulder", "right_shoulder")):
        if usable(left):
            new_cam[idx[left]] = hint(left) * ray(left)
            moved.append(left)
        if usable(right):
            if usable(left):
                width = float(np.linalg.norm(cam_old[idx[right]] - cam_old[idx[left]]))
                new_cam[idx[right]] = _depth_on_ray(ray(right), new_cam[idx[left]], width, hint(right)) * ray(right)
            else:
                new_cam[idx[right]] = hint(right) * ray(right)
            moved.append(right)
    for parent, child in CHAINS:
        if not usable(child):
            # Keep the joint where EgoExoMoCap has it relative to its (possibly moved) parent.
            new_cam[idx[child]] = new_cam[idx[parent]] + (cam_old[idx[child]] - cam_old[idx[parent]])
            continue
        length = float(np.linalg.norm(cam_old[idx[child]] - cam_old[idx[parent]]))
        s = _depth_on_ray(ray(child), new_cam[idx[parent]], length, hint(child))
        new_cam[idx[child]] = s * ray(child)
        moved.append(child)

    def delta(name):
        return new_cam[idx[name]] - cam_old[idx[name]]

    d_hips = (delta("left_hip") + delta("right_hip")) / 2
    d_shoulders = (delta("left_shoulder") + delta("right_shoulder")) / 2
    follow = {"pelvis": (1.0, 0.0), "spine1": (0.75, 0.25), "spine2": (0.5, 0.5), "spine3": (0.25, 0.75),
              "neck": (0.0, 0.5)}  # neck: halfway to the Quest-anchored head
    for name, (wh, ws) in follow.items():
        if name in idx:
            new_cam[idx[name]] = cam_old[idx[name]] + wh * d_hips + ws * d_shoulders
    for side in ("left", "right"):
        collar = f"{side}_collar"
        if collar in idx:
            new_cam[idx[collar]] = cam_old[idx[collar]] + 0.5 * delta(f"{side}_shoulder") + 0.25 * d_shoulders
        foot, ankle, knee = f"{side}_foot", f"{side}_ankle", f"{side}_knee"
        if foot in idx:
            turn = _rotation_between(cam_old[idx[ankle]] - cam_old[idx[knee]], new_cam[idx[ankle]] - new_cam[idx[knee]])
            new_cam[idx[foot]] = new_cam[idx[ankle]] + turn @ (cam_old[idx[foot]] - cam_old[idx[ankle]])

    new = camera.camera_to_reference(new_cam)

    def error(points):
        errs = [np.linalg.norm(camera.project(points[idx[n]]) - kp[n]) for n in kp
                if n in idx and usable(n) and camera.project(points[idx[n]]) is not None]
        return float(np.mean(errs)) if errs else None

    info = {"moved": moved, "error_before_px": error(old), "error_after_px": error(new),
            "depth_hint": "mediapipe" if mp is not None else "egoexomocap"}
    return new, info
