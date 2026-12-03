"""MediaPipe Pose (33 landmarks) names, bones and pose templates."""

import json
from pathlib import Path

import numpy as np

MP_NAMES = [
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_pinky", "right_pinky", "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_foot_index", "right_foot_index",
]
IDX = {name: i for i, name in enumerate(MP_NAMES)}

# Lines drawn between joints (by name) for the stick figure in Unity.
MP_BONES = [
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"), ("left_ankle", "left_foot_index"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"), ("right_ankle", "right_foot_index"),
    ("left_ear", "left_eye"), ("left_eye", "nose"), ("nose", "right_eye"), ("right_eye", "right_ear"),
]

# Limb directions compared when matching a pose. "mid_*" are midpoints of the left/right pair.
MATCH_SEGMENTS = [
    ("mid_hip", "mid_shoulder"),
    ("mid_shoulder", "nose"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
]

# Short names of MATCH_SEGMENTS for messages (same order).
SEGMENT_LABELS = ["torso", "neck", "L upper arm", "L forearm", "R upper arm", "R forearm",
                  "L thigh", "L shin", "R thigh", "R shin"]


def joint(points, vis, name):
    """Position and visibility of a named joint; mid_X is the midpoint of left_X and right_X."""
    if name.startswith("mid_"):
        a, b = IDX["left_" + name[4:]], IDX["right_" + name[4:]]
        return (points[a] + points[b]) * 0.5, min(vis[a], vis[b])
    i = IDX[name]
    return points[i], vis[i]


def segment_directions(world, vis, depth_weight=0.5, min_visibility=0.5):
    """Unit direction per MATCH_SEGMENTS entry from MediaPipe world landmarks (N x 3).

    depth_weight scales z before normalising: monocular depth is noisier than x/y.
    Returns (directions K x 3, valid K bools)."""
    world = np.asarray(world, dtype=float)
    vis = np.asarray(vis, dtype=float)
    scale = np.array([1.0, 1.0, depth_weight])
    dirs = np.zeros((len(MATCH_SEGMENTS), 3))
    valid = np.zeros(len(MATCH_SEGMENTS), dtype=bool)
    for k, (a, b) in enumerate(MATCH_SEGMENTS):
        pa, va = joint(world, vis, a)
        pb, vb = joint(world, vis, b)
        d = (pb - pa) * scale
        n = np.linalg.norm(d)
        if n > 1e-6 and min(va, vb) >= min_visibility:
            dirs[k] = d / n
            valid[k] = True
    return dirs, valid


def hidden_segments(world, vis, min_visibility=0.5):
    """SEGMENT_LABELS of the limbs a pose does not show (out of the frame or hidden behind the body).

    Matching compares only the limbs the template shows, so a template without arms or legs is matched by
    almost any pose."""
    _, valid = segment_directions(world, vis, min_visibility=min_visibility)
    return [label for label, ok in zip(SEGMENT_LABELS, valid) if not ok]


class PoseTemplate:
    """One target pose for one or more people, recorded from the booth camera."""

    def __init__(self, name, people):
        self.name = name
        self.people = people  # list of {"world": N x 3, "visibility": N}

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        people = [{"world": np.asarray(p["world"], float), "visibility": np.asarray(p["visibility"], float)}
                  for p in data["people"]]
        if not people:
            raise ValueError(f"{path}: template has no people")
        return cls(data.get("name", Path(path).stem), people)

    def save(self, path):
        data = {
            "name": self.name,
            "landmark_names": MP_NAMES,
            "people": [{"world": np.round(p["world"], 5).tolist(), "visibility": np.round(p["visibility"], 3).tolist()}
                       for p in self.people],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def segment_endpoints(world):
    """MATCH_SEGMENTS as K x 2 x 3 start/end points (same axes as `world`), for drawing."""
    world = np.asarray(world, dtype=float)
    ones = np.ones(len(world))
    return np.array([[joint(world, ones, a)[0], joint(world, ones, b)[0]] for a, b in MATCH_SEGMENTS])


YAW_STEPS = np.radians(np.arange(0.0, 360.0, 5.0))


def turned_about_vertical(world, angle):
    """MediaPipe world landmarks (y down) turned by `angle` radians about the vertical axis through the hips."""
    c, s = np.cos(angle), np.sin(angle)
    w = np.asarray(world, dtype=float)
    out = w.copy()
    out[:, 0] = c * w[:, 0] + s * w[:, 2]
    out[:, 2] = -s * w[:, 0] + c * w[:, 2]
    return out


def segment_scores(template_person, world, vis, depth_weight=0.5, min_visibility=0.5, yaw_invariant=False,
                   arm_focus=0.0):
    """Per-segment cosine between template and live directions (NaN where either side is not visible),
    and how many segments the template has. yaw_invariant: the live pose is first turned about the vertical to the
    angle (5 degree steps) that fits the template best, so the pose counts whichever way the person faces.
    arm_focus: only used by pose_similarity (accepted here so both take the same options)."""
    td, tv = segment_directions(template_person["world"], template_person["visibility"], depth_weight, min_visibility)
    # Live limb vectors (unscaled), turned about the vertical by every candidate angle at once.
    world = np.asarray(world, dtype=float)
    vis = np.asarray(vis, dtype=float)
    diffs = np.zeros((len(MATCH_SEGMENTS), 3))
    seen = np.zeros(len(MATCH_SEGMENTS), dtype=bool)
    for k, (a, b) in enumerate(MATCH_SEGMENTS):
        pa, va = joint(world, vis, a)
        pb, vb = joint(world, vis, b)
        diffs[k] = pb - pa
        seen[k] = min(va, vb) >= min_visibility
    angles = YAW_STEPS if yaw_invariant else np.zeros(1)
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    turned = np.stack([c * diffs[:, 0] + s * diffs[:, 2],
                       np.broadcast_to(diffs[:, 1], c.shape[:1] + diffs[:, 1].shape),
                       (-s * diffs[:, 0] + c * diffs[:, 2]) * depth_weight], axis=-1)  # angles x K x 3
    norms = np.linalg.norm(turned, axis=-1)
    both = tv & seen & (norms > 1e-6)
    dots = np.sum(td * turned, axis=-1) / np.where(norms > 1e-6, norms, 1.0)
    all_cos = np.where(both, np.clip(dots, -1.0, 1.0), np.nan)
    totals = np.where(both, all_cos, 0.0).sum(axis=1)
    cos = all_cos[int(np.argmax(totals))]
    return cos, int(tv.sum())


# MATCH_SEGMENTS indices of each arm (upper arm, forearm).
ARM_SEGMENTS = ((2, 3), (4, 5))


def pose_similarity(template_person, world, vis, depth_weight=0.5, min_visibility=0.5, min_segments=6,
                    yaw_invariant=False, arm_focus=0.0):
    """Mean cosine similarity over limbs visible in both poses; 0 when too few limbs are visible.

    arm_focus (0..1), for hand techniques: the stance and torso are most of the segments, so standing with the arms
    down already scores ~0.75 against a punch. With arm_focus f the score is at most (1-f) * mean + f * (the worse
    arm's mean cosine), i.e. both arms have to be where the template has them."""
    cos, needed = segment_scores(template_person, world, vis, depth_weight, min_visibility, yaw_invariant)
    both = ~np.isnan(cos)
    # Limbs the template needs but the live pose hides count as misses.
    if both.sum() < min(min_segments, needed):
        return 0.0
    score = float(cos[both].mean() * both.sum() / max(1, needed))
    if arm_focus > 0:
        worst_arm = min(float(np.nan_to_num(cos[list(arm)], nan=0.0).mean()) for arm in ARM_SEGMENTS)
        score = min(score, (1.0 - arm_focus) * score + arm_focus * worst_arm)
    return score


def match_people(template, people, **kwargs):
    """Best assignment of detected people to the template's people.

    people: list of (world N x 3, visibility N). Returns (score, assignment) where score is the
    worst per-person similarity of the best assignment, and assignment[i] is the detected index
    for template person i. Returns (0.0, None) when fewer people are detected than the template needs."""
    need = len(template.people)
    if len(people) < need:
        return 0.0, None
    scores = np.array([[pose_similarity(tp, w, v, **kwargs) for (w, v) in people] for tp in template.people])
    best = (0.0, None)
    for perm in _permutations(range(len(people)), need):
        s = min(scores[i, j] for i, j in enumerate(perm))
        if best[1] is None or s > best[0]:
            best = (float(s), list(perm))
    return best


def _permutations(items, k):
    items = list(items)
    if k == 0:
        yield ()
        return
    for i, x in enumerate(items):
        for rest in _permutations(items[:i] + items[i + 1:], k - 1):
            yield (x,) + rest
