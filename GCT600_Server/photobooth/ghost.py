"""Show the target pose on the camera image: a ghost skeleton laid over each person, and a reference card.

The ghost is the template's world landmarks drawn at the person's hip, at the person's own pixels-per-metre
scale, so following it limb by limb is the same as matching the template. With nobody in view it stands in
the middle of the frame so people can see the pose before stepping in.
"""

import cv2
import numpy as np

from .skeleton import IDX, MP_BONES

# Limbs whose image length / world length gives a person's pixels per metre.
SCALE_SEGMENTS = [("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
                  ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
                  ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"),
                  ("left_hip", "left_knee"), ("right_hip", "right_knee"),
                  ("left_knee", "left_ankle"), ("right_knee", "right_ankle")]
PERSON_HEIGHT_M = 1.7


def _hip_centre(points):
    return (points[IDX["left_hip"]] + points[IDX["right_hip"]]) * 0.5


def pixels_per_metre(person, width, height, min_visibility=0.5, min_length=0.1):
    """Median image/world length ratio over limbs that lie roughly in the image plane, or None."""
    px = person.image[:, :2] * (width, height)
    ratios = []
    for a, b in SCALE_SEGMENTS:
        ia, ib = IDX[a], IDX[b]
        if min(person.visibility[ia], person.visibility[ib]) < min_visibility:
            continue
        world_xy = np.linalg.norm(person.world[ia, :2] - person.world[ib, :2])
        if world_xy >= min_length:  # foreshortened limbs give no scale
            ratios.append(np.linalg.norm(px[ia] - px[ib]) / world_xy)
    return float(np.median(ratios)) if ratios else None


def ghost_points(template_world, anchor_px, scale):
    """Template world landmarks (hip-centred, x right, y down, metres) as image pixels around anchor_px."""
    world = np.asarray(template_world, float)
    return np.asarray(anchor_px, float) + (world[:, :2] - _hip_centre(world)[:2]) * scale


def default_placement(template_world, width, height):
    """Anchor and scale that stand the ghost in the middle of an empty frame, about 70 % of its height."""
    scale = 0.7 * height / PERSON_HEIGHT_M
    world = np.asarray(template_world, float)
    feet = max(world[IDX["left_ankle"], 1], world[IDX["right_ankle"], 1]) - _hip_centre(world)[1]
    return (width * 0.5, height * 0.92 - feet * scale), scale


class GhostTracker:
    """Smooths each person's anchor and scale so the ghost does not shake with the landmarks."""

    def __init__(self, smoothing=0.6):
        self.smoothing = smoothing
        self._state = {}  # person id -> (anchor, scale)

    def place(self, pid, person, width, height):
        anchor = _hip_centre(person.image[:, :2] * (width, height))
        scale = pixels_per_metre(person, width, height)
        previous = self._state.get(pid)
        if scale is None:
            if previous is None:
                return None
            scale = previous[1]
        if previous is not None:
            k = self.smoothing
            anchor = k * previous[0] + (1 - k) * anchor
            scale = k * previous[1] + (1 - k) * scale
        self._state[pid] = (anchor, scale)
        return anchor, scale

    def forget_except(self, ids):
        for pid in list(self._state):
            if pid not in ids:
                del self._state[pid]


def draw_skeleton(frame_bgr, points, color, thickness, alpha=1.0, head=True):
    """MP_BONES between pixel points, blended with `alpha`."""
    layer = frame_bgr.copy() if alpha < 1.0 else frame_bgr
    for a, b in MP_BONES:
        pa, pb = points[IDX[a]], points[IDX[b]]
        cv2.line(layer, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), color, thickness, cv2.LINE_AA)
    if head:
        ears = np.linalg.norm(points[IDX["left_ear"]] - points[IDX["right_ear"]])
        nose = points[IDX["nose"]]
        cv2.circle(layer, (int(nose[0]), int(nose[1])), max(6, int(ears * 0.8)), color, thickness, cv2.LINE_AA)
    if alpha < 1.0:
        cv2.addWeighted(layer, alpha, frame_bgr, 1 - alpha, 0, dst=frame_bgr)
    return frame_bgr


def make_card(template_world, photo_bgr, size):
    """Reference card (size x size) for the target: the photo taken with R when there is one, otherwise the
    template drawn as a skeleton."""
    card = np.full((size, size, 3), 40, np.uint8)
    if photo_bgr is not None and photo_bgr.size:
        h, w = photo_bgr.shape[:2]
        s = size / max(h, w)
        small = cv2.resize(photo_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
        card[y:y + small.shape[0], x:x + small.shape[1]] = small
        return card
    world = np.asarray(template_world, float)
    span = world[:, :2].max(axis=0) - world[:, :2].min(axis=0)
    scale = 0.8 * size / max(float(span.max()), 1e-3)
    centre = (world[:, :2].max(axis=0) + world[:, :2].min(axis=0)) * 0.5
    points = (world[:, :2] - centre) * scale + size * 0.5
    return draw_skeleton(card, points, (255, 230, 120), max(2, size // 60))


def photo_crop(frame_bgr, people, margin=0.15):
    """The part of the frame around everyone in it, for the template's reference photo."""
    h, w = frame_bgr.shape[:2]
    boxes = []
    for p in people:
        seen = p.visibility > 0.5
        if seen.any():
            px = p.image[seen, :2] * (w, h)
            boxes.append((px.min(axis=0), px.max(axis=0)))
    if not boxes:
        return frame_bgr.copy()
    lo = np.min([b[0] for b in boxes], axis=0)
    hi = np.max([b[1] for b in boxes], axis=0)
    pad = (hi - lo) * margin + 20
    x0, y0 = np.maximum(lo - pad, 0).astype(int)
    x1, y1 = np.minimum(hi + pad, (w, h)).astype(int)
    return frame_bgr[y0:y1, x0:x1].copy()
