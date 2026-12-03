"""Choose the final shot frame again once EgoExoMoCap has the whole window (config "egoexomocap.reselect").

The live trigger only picks a candidate frame. EgoExoMoCap infers every frame of its 96-frame window anyway, so
with "all_frames" its server returns them all, and the frame nearest a 3D template inside
[candidate - before_frames, candidate + after_frames] becomes the shot. No extra inference runs.

Score: the same 10 limb directions and mean cosine as skeleton.pose_similarity, computed from named 3D joints
(SMPL joints of EgoExoMoCap, or MediaPipe landmarks), with full depth (no depth_weight).

3D templates (<templates_dir>/<target>.3d.json, reference space, Unity axes):
    {"name", "source": "egoexomocap" | "mediapipe", "names": [...], "positions": flat x, y, z per name}
  - "egoexomocap": recorded from the expert wearing a Quest (make_template3d.py), the same model and space as the
    result it is compared with. Preferred.
  - "mediapipe": the booth's MediaPipe template turned into the reference space with the calibrated camera
    (from_mediapipe). Fallback when no recording exists; its depth is MediaPipe's guess.
"""

import json
from pathlib import Path

import numpy as np

from .skeleton import MATCH_SEGMENTS, MP_NAMES

TEMPLATE_SUFFIX = ".3d.json"


def named_directions(names, positions):
    """Unit direction per MATCH_SEGMENTS entry from named 3D points ("mid_x" = midpoint of left_x and right_x).
    Returns (K x 3 directions, K valid bools); a segment is invalid when a name is missing."""
    pts = np.asarray(positions, float).reshape(-1, 3)
    index = {n: i for i, n in enumerate(names)}

    def point(name):
        if name.startswith("mid_"):
            a, b = index.get("left_" + name[4:]), index.get("right_" + name[4:])
            return None if a is None or b is None else (pts[a] + pts[b]) * 0.5
        i = index.get(name)
        return None if i is None else pts[i]

    dirs = np.zeros((len(MATCH_SEGMENTS), 3))
    valid = np.zeros(len(MATCH_SEGMENTS), bool)
    for k, (a, b) in enumerate(MATCH_SEGMENTS):
        pa, pb = point(a), point(b)
        if pa is None or pb is None:
            continue
        d = pb - pa
        n = np.linalg.norm(d)
        if n > 1e-6:
            dirs[k], valid[k] = d / n, True
    return dirs, valid


def similarity_3d(template, names, positions, min_segments=6):
    """Mean cosine over limbs present in both, scaled down for limbs the template has and the pose lacks
    (as skeleton.pose_similarity). 0 when fewer than min_segments match."""
    td, tv = named_directions(template["names"], template["positions"])
    ld, lv = named_directions(names, positions)
    both = tv & lv
    needed = int(tv.sum())
    if both.sum() < min(min_segments, needed) or not both.any():
        return 0.0
    cos = np.clip(np.sum(td[both] * ld[both], axis=1), -1.0, 1.0)
    return float(cos.mean() * both.sum() / max(1, needed))


def search_range(candidate, count, before_frames, after_frames):
    """Frame indices [lo, hi] (inclusive) around `candidate`, clipped to a window of `count` frames."""
    if count <= 0:
        raise ValueError("empty window")
    candidate = int(min(max(candidate, 0), count - 1))
    return max(0, candidate - int(before_frames)), min(count - 1, candidate + int(after_frames))


def choose_frame(template, names, frames, candidate, before_frames, after_frames, min_gain=0.0):
    """frames: T flat position lists (window["positions"]). Returns (chosen index, scores dict index -> score).

    The candidate is kept unless another frame in range beats it by more than min_gain (ties keep the candidate,
    so a flat score never moves the shot)."""
    lo, hi = search_range(candidate, len(frames), before_frames, after_frames)
    candidate = int(min(max(candidate, 0), len(frames) - 1))
    scores = {i: similarity_3d(template, names, frames[i]) for i in range(lo, hi + 1)}
    best = max(scores, key=lambda i: (scores[i], -abs(i - candidate)))
    if scores[best] <= scores[candidate] + min_gain:
        best = candidate
    return best, scores


def from_mediapipe(template_person, camera, name=""):
    """A booth (MediaPipe) template person as a 3D template in the reference space (fallback, see module doc)."""
    from .camera import FLIP_Y
    world = np.asarray(template_person["world"], float)
    positions = (world @ FLIP_Y) @ camera.R.T  # as PlaceholderRefiner: image axes -> Unity axes -> reference
    return {"name": name, "source": "mediapipe", "names": list(MP_NAMES),
            "positions": np.round(positions, 5).reshape(-1).tolist()}


def template_path(templates_dir, target):
    return Path(templates_dir) / f"{target}{TEMPLATE_SUFFIX}"


def save_template(path, template):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(template, indent=1), encoding="utf-8")


def load_template(templates_dir, target, camera=None, fallback=True):
    """The target's 3D template, or the MediaPipe template turned with `camera` when there is none (and fallback
    is on and the camera pose is calibrated), or None."""
    path = template_path(templates_dir, target)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if not fallback or camera is None or not getattr(camera, "pose_calibrated", False):
        return None
    mp_path = Path(templates_dir) / f"{target}.json"
    if not mp_path.exists():
        return None
    from .skeleton import PoseTemplate
    return from_mediapipe(PoseTemplate.load(mp_path).people[0], camera, target)
