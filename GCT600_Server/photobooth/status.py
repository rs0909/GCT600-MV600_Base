"""Live booth status for Unity's PhotoBoothGuide: the target pose, each person's pose and scores, hold progress.

Sent on the relay status channel (config relay.status_channel) several times a second. JsonUtility-friendly:
    {"version": 1, "session", "state", "shot", "total", "target", "rule", "trigger", "threshold", "score", "hold",
     "countdown",                                  # seconds left before R saves a template, -1 when idle
     "template": [{"segments": [...]}],            # one entry per person in the template
     "people": [{"id", "score", "ok", "hold", "taken", "segments": [...], "segment_scores": [...],
                 "slot", "target", "shot"}],    # slot/target/shot: independent sessions (else "", "", -1)
     "slots": [{"id", "target", "shot", "done", "template": [...]}]}   # independent sessions: every slot's own
                                                # progress and target (also out of view); empty otherwise
id: "P0" (left in the camera image) / "P1" (right). hold: 0..1 towards this person's shot and taken: already
shot for this target (rule "each"; otherwise hold is the shared progress and taken is false).
segments: MATCH_SEGMENTS start/end points, flat (K x 2 x 3), hip-centred metres in Unity axes (y up,
x = image right, z = away from the camera). segment_scores: cosine per segment, -2 where not compared.
Scores are -1 when the person was not compared.
"""

import numpy as np

from .camera import FLIP_Y
from .skeleton import MATCH_SEGMENTS, segment_endpoints, segment_scores

STATUS_VERSION = 1


def _segments(world):
    return np.round(segment_endpoints(np.asarray(world, float) @ FLIP_Y).reshape(-1), 4).tolist()


def build_status(session, status, template, people, threshold, rule, match_options, countdown=None, ids=None,
                 trigger="peak", per_person=None, slots=None):
    """status: BoothStatus. template: PoseTemplate or None. people: DetectedPerson list (same order as status).
    per_person / slots: independent sessions (app.independent_status): each person's own template, options and
    threshold, and every slot's progress."""
    ids = ids or [f"P{i}" for i in range(len(people))]
    # Which template person each detected person is compared with.
    compare_with = {}
    if template is not None:
        if len(template.people) == 1:
            compare_with = {i: 0 for i in range(len(people))}
        elif status.matched:
            compare_with = {i: t for t, i in enumerate(status.matched)}

    scores = status.scores or [None] * len(people)
    people_out = []
    for i, person in enumerate(people):
        score = scores[i] if i < len(scores) else None
        own = per_person[i] if per_person and i < len(per_person) else None
        if own is not None:
            if own["template"] is not None and len(own["template"].people) == 1:
                cos, _ = segment_scores(own["template"].people[0], person.world, person.visibility, **own["options"])
                seg = np.where(np.isnan(cos), -2.0, np.round(cos, 3)).tolist()
            else:
                seg = [-2.0] * len(MATCH_SEGMENTS)
        elif i in compare_with:
            cos, _ = segment_scores(template.people[compare_with[i]], person.world, person.visibility, **match_options)
            seg = np.where(np.isnan(cos), -2.0, np.round(cos, 3)).tolist()
        else:
            seg = [-2.0] * len(MATCH_SEGMENTS)
        hold = status.holds[i] if status.holds and i < len(status.holds) else status.hold
        taken = bool(status.taken and i < len(status.taken) and status.taken[i])
        limit = own["threshold"] if own is not None else threshold
        people_out.append({"id": ids[i], "score": -1.0 if score is None else round(float(score), 3),
                           "ok": score is not None and score >= limit,
                           "slot": own["slot"] if own else "", "target": own["target"] if own else "",
                           "shot": own["shot"] if own else -1,
                           "hold": round(float(hold), 3), "taken": taken,
                           "segments": _segments(person.world), "segment_scores": seg})

    return {
        "version": STATUS_VERSION, "session": session, "state": status.state, "shot": status.shot_index,
        "total": status.total, "target": status.target or "", "rule": rule, "trigger": trigger, "threshold": threshold,
        "score": round(float(status.score), 3), "hold": round(float(status.hold), 3),
        "countdown": -1.0 if countdown is None else round(float(countdown), 2),
        "template": [] if template is None else [{"segments": _segments(p["world"])} for p in template.people],
        "people": people_out,
        "slots": [{"id": s_["id"], "target": s_["target"], "shot": s_["shot"], "done": s_["done"],
                   "template": [] if s_["template"] is None else [{"segments": _segments(p["world"])}
                                                                  for p in s_["template"].people]}
                  for s_ in (slots or [])],
    }
