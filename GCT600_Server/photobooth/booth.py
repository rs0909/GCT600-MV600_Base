"""When to take a shot. No I/O here.

Rule (one-person expert template copied by everyone in front of the camera; each person has their own score):
  "each": every person is shot on their own; the booth moves to the next target once everyone in the frame
          has their shot (S skips someone who cannot get it).
  "all":  one shot of the whole frame when everyone matches (score = the lowest).
  "any":  one shot of the whole frame when one person matches.
A template recorded with several people is always matched as a group (best assignment, lowest score).

Trigger (when a score counts as a shot):
  "peak": the target pose is a moment inside a movement (a kick passes through it). A pass starts when the
          score rises above `enter`; the best frame of the pass is remembered; the pass ends when the score
          falls `drop` below its peak (or below `enter`). If the peak reached `threshold`, the shot is the
          peak frame, taken from the past. A held pose that stops improving for `settle_seconds` above the
          threshold is shot too, so still poses work.
  "hold": the score must stay above `threshold` for `hold_seconds`; the shot is the frame that completes it.
  "still": for held poses. Like "hold", but the person must also keep still: the smoothed mean speed of the limb
          joints (MediaPipe world, hip-centred) and of their Quest head (when the app knows it) must stay below
          `max_joint_speed` / `max_head_speed` (m/s) for `hold_seconds`. The shot is the best frame of that stretch.
  "extreme": for moments inside a movement (kicks). During a pass (score above `enter`), the shot is the frame
          where `metric` ("kick_height" or "leg_extension") is largest among frames scoring at least `min_score`
          (default: threshold); the pass ends `settle_seconds` after the metric last grew.
Each target may use its own trigger and settings: Booth(per_target={"pose3": {"trigger": "extreme", ...}}).
Without per_target every target uses the booth's own trigger, exactly as before.

Independent sessions (Booth(independent=True), rule "each"): every person (id, e.g. their Quest slot) goes through
the targets at their own pace: their own target, trigger and cooldown; a shot moves only that person on. The
session is done when everyone seen has all their shots. Captures carry their target and shot index.

rearm(): after a template is recorded the expert is still standing in the pose; the booth then waits until each
person (or the group) has left it (score below `enter`) before it can shoot that target.
"""

from dataclasses import dataclass

import numpy as np

from .skeleton import IDX, match_people, pose_similarity

RULES = ("each", "all", "any")
TRIGGERS = ("peak", "hold", "still", "extreme")
# Per-target keys that change how people are scored rather than when the shot is taken.
SCORE_KEYS = ("depth_weight", "min_visibility", "yaw_invariant", "arm_focus")


@dataclass
class Capture:
    """One shot to save: people `indices` (None: everyone) of the frame passed to Booth.update as `frame`."""
    frame: object
    indices: list
    matched: list
    score: float
    time: float
    target: str = None      # independent sessions: this person's target and shot index
    shot_index: int = None


@dataclass
class BoothStatus:
    state: str            # "matching", "no-template", "cooldown", "done"
    shot_index: int       # the current target's index (shots completed so far in this session)
    total: int
    target: str = None
    score: float = 0.0
    hold: float = 0.0     # 0..1: hold progress, or for "peak" how close the current pass is to the threshold
    fire: bool = False    # True on the frame a shot is decided
    matched: list = None  # people matched to the template (this frame)
    scores: list = None   # per detected person (None: not compared), same order as the people given
    holds: list = None    # per detected person, rule "each"
    taken: list = None    # per detected person: already shot for this target, rule "each"
    captures: list = None  # Capture per shot decided on this update
    targets: list = None   # independent sessions: per detected person, their current target (None: done)
    shot_indices: list = None  # per detected person, their shot index
    progress: dict = None  # person id -> shots done, everyone seen this session


class PeakTrigger:
    """Finds the best moment of each pass through the target pose (see the module docstring)."""

    MIN_GAIN = 0.005  # smaller rises of the smoothed score do not restart the settle time

    def __init__(self, threshold, enter=0.75, drop=0.04, settle_seconds=0.4, smoothing=0.5):
        self.threshold, self.enter, self.drop = threshold, enter, drop
        self.settle_seconds, self.smoothing = settle_seconds, smoothing
        self.reset()

    def reset(self):
        self._smoothed = None
        self._active = False
        self._best = None           # (raw score, time, payload) of the best frame in this pass
        self._best_smoothed = 0.0
        self._best_since = 0.0      # when the smoothed peak last improved

    @property
    def progress(self):
        if not self._active:
            return 0.0
        return min(1.0, max(0.0, (self._best[0] - self.enter) / max(1e-6, self.threshold - self.enter)))

    def update(self, now, score, payload, pose=None):
        """Returns (score, time, payload) of the peak frame when a pass that reached the threshold ends."""
        k = self.smoothing
        self._smoothed = score if self._smoothed is None else k * self._smoothed + (1 - k) * score
        s = self._smoothed
        if not self._active:
            if s < self.enter:
                return None
            self._active = True
            self._best, self._best_smoothed, self._best_since = (score, now, payload), s, now
            return None
        if score > self._best[0]:
            self._best = (score, now, payload)
        if s > self._best_smoothed + self.MIN_GAIN:  # the smoothed score creeps up forever on a held pose
            self._best_smoothed, self._best_since = s, now
        peaked = self._best[0] >= self.threshold
        ended = (s < self.enter - 0.05 or
                 (peaked and (s <= self._best_smoothed - self.drop or now - self._best_since >= self.settle_seconds)))
        if not ended:
            return None
        best = self._best
        self._active, self._best, self._best_smoothed = False, None, 0.0
        return best if best[0] >= self.threshold else None


class HoldTrigger:
    """The score stays above the threshold for hold_seconds; the completing frame is the shot."""

    def __init__(self, threshold, hold_seconds=0.6):
        self.threshold, self.hold_seconds = threshold, hold_seconds
        self.reset()

    def reset(self):
        self._start = None
        self._progress = 0.0

    @property
    def progress(self):
        return self._progress

    def update(self, now, score, payload, pose=None):
        if score < self.threshold:
            self.reset()
            return None
        if self._start is None:
            self._start = now
        self._progress = 1.0 if self.hold_seconds <= 0 else min(1.0, (now - self._start) / self.hold_seconds)
        if self._progress < 1.0:
            return None
        self.reset()
        return score, now, payload


# Joints whose speed tells whether a person keeps still. MediaPipe world landmarks are hip-centred, so this is the
# posture's speed; the Quest head speed (when known) covers moving the whole body.
STILL_JOINTS = [IDX[n] for n in ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                                 "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
                                 "right_ankle")]
LEGS = (("left_hip", "left_knee", "left_ankle"), ("right_hip", "right_knee", "right_ankle"))


def kick_height(world, vis, min_visibility=0.5):
    """Highest ankle above its own hip, metres (MediaPipe world, y down); negative when standing. None: no leg seen."""
    best = None
    for hip, _, ankle in LEGS:
        if min(vis[IDX[hip]], vis[IDX[ankle]]) < min_visibility:
            continue
        h = float(world[IDX[hip], 1] - world[IDX[ankle], 1])
        best = h if best is None else max(best, h)
    return best


def leg_extension(world, vis, min_visibility=0.5):
    """Straightest leg: hip-ankle distance / (thigh + shin length); 1 = fully stretched. None: no leg seen."""
    best = None
    for hip, knee, ankle in LEGS:
        if min(vis[IDX[hip]], vis[IDX[knee]], vis[IDX[ankle]]) < min_visibility:
            continue
        h, k, a = world[IDX[hip]], world[IDX[knee]], world[IDX[ankle]]
        length = np.linalg.norm(k - h) + np.linalg.norm(a - k)
        if length < 1e-6:
            continue
        e = float(np.linalg.norm(a - h) / length)
        best = e if best is None else max(best, e)
    return best


METRICS = {"kick_height": kick_height, "leg_extension": leg_extension}


def pose_parts(pose):
    """(world, visibility, head position or None) from a (world, vis[, head]) tuple."""
    world, vis = np.asarray(pose[0], float), np.asarray(pose[1], float)
    head = pose[2] if len(pose) > 2 and pose[2] is not None else None
    return world, vis, None if head is None else np.asarray(head, float)


class StillTrigger:
    """Held poses: the score stays above the threshold while the limbs and the Quest head keep still."""

    def __init__(self, threshold, hold_seconds=0.6, max_joint_speed=0.6, max_head_speed=0.3, smoothing=0.5):
        self.threshold, self.hold_seconds = threshold, hold_seconds
        self.max_joint_speed, self.max_head_speed, self.smoothing = max_joint_speed, max_head_speed, smoothing
        self._last = None  # (time, world, head) of the previous frame
        self.joint_speed = self.head_speed = None
        self.reset()

    def reset(self):
        self._start = None
        self._best = None
        self._progress = 0.0

    @property
    def progress(self):
        return self._progress

    def _smooth(self, old, new):
        return new if old is None else self.smoothing * old + (1 - self.smoothing) * new

    def _still(self, now, pose):
        """Updates the speeds; True when the person keeps still. Without pose data (group rules) always True."""
        if pose is None:
            return True
        world, _, head = pose_parts(pose)
        last, self._last = self._last, (now, world, head)
        if last is None or not 0 < now - last[0] <= 0.5:
            self.joint_speed = self.head_speed = None
            return False  # no speed yet
        dt = now - last[0]
        speed = float(np.mean(np.linalg.norm(world[STILL_JOINTS] - last[1][STILL_JOINTS], axis=1)) / dt)
        self.joint_speed = self._smooth(self.joint_speed, speed)
        if head is not None and last[2] is not None:
            self.head_speed = self._smooth(self.head_speed, float(np.linalg.norm(head - last[2]) / dt))
        else:
            self.head_speed = None
        return (self.joint_speed <= self.max_joint_speed and
                (self.head_speed is None or self.head_speed <= self.max_head_speed))

    def update(self, now, score, payload, pose=None):
        still = self._still(now, pose)
        if score < self.threshold or not still:
            self.reset()
            return None
        if self._start is None:
            self._start = now
        if self._best is None or score > self._best[0]:
            self._best = (score, now, payload)
        self._progress = 1.0 if self.hold_seconds <= 0 else min(1.0, (now - self._start) / self.hold_seconds)
        if self._progress < 1.0:
            return None
        best = self._best
        self.reset()
        return best


class ExtremeTrigger:
    """Moments inside a movement: the frame of a pass where `metric` is largest (see the module docstring)."""

    def __init__(self, threshold, enter=0.75, settle_seconds=0.4, metric="kick_height", min_score=None,
                 smoothing=0.5, min_visibility=0.5):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {sorted(METRICS)}, not {metric!r}")
        self.threshold, self.enter, self.settle_seconds = threshold, enter, settle_seconds
        self.metric, self.min_visibility = METRICS[metric], min_visibility
        self.min_score = threshold if min_score is None else min_score
        self.smoothing = smoothing
        self._smoothed = None
        self._reset_pass()

    def _reset_pass(self):
        self._active = False
        self._best = None       # (score, time, payload) of the frame with the largest metric
        self._best_metric = None
        self._best_since = 0.0
        self._best_score = 0.0  # for progress

    def reset(self):
        self._smoothed = None
        self._reset_pass()

    @property
    def progress(self):
        if not self._active:
            return 0.0
        return min(1.0, max(0.0, (self._best_score - self.enter) / max(1e-6, self.min_score - self.enter)))

    def update(self, now, score, payload, pose=None):
        k = self.smoothing
        self._smoothed = score if self._smoothed is None else k * self._smoothed + (1 - k) * score
        s = self._smoothed
        if not self._active:
            if s < self.enter:
                return None
            self._active, self._best_since = True, now
        self._best_score = max(self._best_score, score)
        if pose is not None and score >= self.min_score:
            world, vis, _ = pose_parts(pose)
            m = self.metric(world, vis, self.min_visibility)
            if m is not None and (self._best_metric is None or m > self._best_metric):
                self._best, self._best_metric, self._best_since = (score, now, payload), m, now
        ended = s < self.enter - 0.05 or (self._best is not None and now - self._best_since >= self.settle_seconds)
        if not ended:
            return None
        best = self._best
        self._reset_pass()
        return best


class Booth:
    def __init__(self, targets, templates, threshold=0.9, hold_seconds=0.6, cooldown_seconds=2.0, match_options=None,
                 rule="each", trigger="peak", enter=0.75, drop=0.04, settle_seconds=0.4, per_target=None,
                 independent=False, shot_timeout=None):
        """targets: template names in shot order. templates: name -> PoseTemplate (missing names are allowed).
        per_target: target -> {"trigger", trigger settings, "threshold", "depth_weight", "min_visibility"}
        overriding the booth's own for that target (see the module docstring).
        shot_timeout: independent sessions, seconds; a person not shot by then (counted from when their target
        could first be shot) is shot at their best-scoring frame of that time. None: no timeout."""
        if not targets:
            raise ValueError("At least one target is needed")
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}, not {rule!r}")
        if trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {TRIGGERS}, not {trigger!r}")
        self.rule, self.trigger = rule, trigger
        self.independent = bool(independent) and rule == "each"
        self.targets = list(targets)
        self.templates = templates
        self.threshold = threshold
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self.enter, self.drop, self.settle_seconds = enter, drop, settle_seconds
        self.match_options = match_options or {}
        self.per_target = {k: dict(v) for k, v in (per_target or {}).items()}
        self.shot_timeout = float(shot_timeout) if shot_timeout else None
        for name, settings in self.per_target.items():
            if settings.get("trigger", trigger) not in TRIGGERS:
                raise ValueError(f"{name}: trigger must be one of {TRIGGERS}, not {settings['trigger']!r}")
            self._make_trigger(name)  # a wrong setting fails here, not at the first frame of that target
        self.reset()

    def trigger_for(self, target):
        return self.per_target.get(target, {}).get("trigger", self.trigger)

    def threshold_for(self, target):
        return self.per_target.get(target, {}).get("threshold", self.threshold)

    def options_for(self, target):
        """Scoring options (match_options with this target's overrides)."""
        own = self.per_target.get(target, {})
        return dict(self.match_options, **{k: own[k] for k in SCORE_KEYS if k in own})

    def _make_trigger(self, target=None):
        target = self.current_target if target is None else target
        own = self.per_target.get(target, {})
        kind, threshold = self.trigger_for(target), self.threshold_for(target)
        if kind == "peak":
            return PeakTrigger(threshold, own.get("enter", self.enter), own.get("drop", self.drop),
                               own.get("settle_seconds", self.settle_seconds))
        if kind == "hold":
            return HoldTrigger(threshold, own.get("hold_seconds", self.hold_seconds))
        if kind == "still":
            return StillTrigger(threshold, own.get("hold_seconds", self.hold_seconds),
                                **{k: own[k] for k in ("max_joint_speed", "max_head_speed") if k in own})
        return ExtremeTrigger(threshold, own.get("enter", self.enter), own.get("settle_seconds", self.settle_seconds),
                              **{k: own[k] for k in ("metric", "min_score") if k in own})

    def reset(self):
        self.shot_index = 0
        self._cooldown_until = None
        self._progress = {}      # independent sessions: person id -> shots done
        self._cooldowns = {}     # person id -> no shot before this time
        self._own = {}           # person id -> (target, trigger)
        self._gates = {}         # person id -> False while their headset is not at the shot step (gate())
        self._since = {}         # person id -> (target, time it could first be shot), for shot_timeout
        self._best = {}          # person id -> (score, time, frame, index): best frame since then
        self._next_target()

    # ---- independent sessions driven by the headsets (photobooth/headset_steps.py) ----

    def gate(self, pid, allowed, shot=None):
        """Shoot `pid` only while `allowed` (their headset shows a shot). shot: the headset's shot index; the
        person's progress follows it forward (a step skipped in the headset is skipped here too), never back (the
        headset still shows the shot just taken for a moment)."""
        self._gates[pid] = bool(allowed)
        if shot is not None and 0 <= int(shot) <= self.total and int(shot) > self._progress.get(pid, 0):
            self._progress[pid] = int(shot)
            self._clear(pid)

    def ungate(self, pid):
        """No headset session for `pid`: shoot them whenever they match (the default)."""
        self._gates.pop(pid, None)

    def reset_person(self, pid):
        """A new visitor in `pid`'s place: their shots start again from the first target."""
        self._progress.pop(pid, None)
        self._cooldowns.pop(pid, None)
        self._clear(pid)

    def progress_of(self, pid):
        return self._progress.get(pid, 0)

    def _clear(self, pid):
        self._own.pop(pid, None)
        self._since.pop(pid, None)
        self._best.pop(pid, None)

    def _next_target(self):
        self._group = self._make_trigger()  # rules "all"/"any" and group templates
        self._people = {}                   # person id -> trigger, rule "each"
        self._taken = set()                 # person ids shot for the current target, rule "each"
        self._rearm = False                 # True after rearm(): people must leave the pose first
        self._armed = set()                 # person ids that have left it since, rule "each"
        self._group_armed = True

    def rearm(self):
        """Do not shoot the current target until the people in the pose have left it (see the module docstring)."""
        self._group, self._people = self._make_trigger(), {}
        self._own = {}
        self._rearm, self._armed, self._group_armed = True, set(), False

    @property
    def total(self):
        return len(self.targets)

    @property
    def current_target(self):
        return self.targets[self.shot_index] if self.shot_index < self.total else None

    def skip(self):
        if self.independent:  # everyone seen moves on by one target
            for pid, done in self._progress.items():
                self._progress[pid] = min(self.total, done + 1)
            self._own = {}
            self.shot_index = min(self._progress.values()) if self._progress else min(self.total, self.shot_index + 1)
            return
        if self.shot_index < self.total:
            self.shot_index += 1
        self._next_target()

    def update(self, now, people, manual=False, ids=None, frame=None):
        """people: list of (world N x 3, visibility N[, Quest head position or None]) for this frame; ids: a stable
        id per person (default by position); frame: anything the caller needs to save a shot of this frame later
        (returned in Capture). manual=True takes a shot of this frame now."""
        if self.independent:
            return self._update_independent(now, people, manual,
                                            ids if ids is not None else [f"P{i}" for i in range(len(people))], frame)
        if self.shot_index >= self.total:
            return BoothStatus("done", self.shot_index, self.total)
        target = self.current_target
        if self._cooldown_until is not None and now < self._cooldown_until and not manual:
            return BoothStatus("cooldown", self.shot_index, self.total, target)
        self._cooldown_until = None

        template = self.templates.get(target)
        if self.rule == "each" and people and (template is None or len(template.people) == 1):
            return self._update_each(now, target, template, people, manual,
                                     ids if ids is not None else [f"P{i}" for i in range(len(people))], frame)

        score, matched, scores = 0.0, None, [None] * len(people)
        if template is not None:
            score, matched, scores = self._score(template, people)
        if manual:
            return self._advance(now, BoothStatus(
                "matching", self.shot_index, self.total, target, score, 1.0, True, matched, scores,
                captures=[Capture(frame, None, matched or list(range(len(people))), score, now)]))
        if template is None:
            return BoothStatus("no-template", self.shot_index, self.total, target, scores=scores)

        if not self._group_armed:
            if matched is None or score < self.enter:
                self._group_armed = True  # the group has left the pose
            else:
                return BoothStatus("matching", self.shot_index, self.total, target, score, 0.0,
                                   matched=matched, scores=scores)
        best = self._group.update(now, score if matched is not None else 0.0, (frame, matched))
        status = BoothStatus("matching", self.shot_index, self.total, target, score, self._group.progress,
                             matched=matched, scores=scores)
        if best is None:
            return status
        best_score, best_time, (best_frame, best_matched) = best
        status.fire, status.hold = True, 1.0
        status.captures = [Capture(best_frame, None, best_matched, best_score, best_time)]
        return self._advance(now, status)

    def _update_each(self, now, target, template, people, manual, ids, frame):
        if template is None:
            scores = [None] * len(people)
        else:
            options = self.options_for(target)
            scores = [pose_similarity(template.people[0], p[0], p[1], **options) for p in people]
        for pid in list(self._people):
            if pid not in ids:  # left the frame: their pass starts over when they come back
                del self._people[pid]

        captures, holds = [], []
        for i, pid in enumerate(ids):
            if pid in self._taken:
                holds.append(1.0)
                continue
            if manual:
                captures.append(Capture(frame, [i], [0], scores[i] or 0.0, now))
                self._taken.add(pid)
                holds.append(1.0)
                continue
            if self._rearm and pid not in self._armed:
                if scores[i] is None or scores[i] >= self.enter:
                    holds.append(0.0)  # still in the pose the template was just recorded from
                    continue
                self._armed.add(pid)
            trigger = self._people.setdefault(pid, self._make_trigger())
            best = trigger.update(now, scores[i] or 0.0, (frame, i), pose=people[i]) \
                if scores[i] is not None else None
            if best is not None:
                best_score, best_time, (best_frame, best_index) = best
                captures.append(Capture(best_frame, [best_index], [0], best_score, best_time))
                self._taken.add(pid)
                del self._people[pid]
            holds.append(1.0 if pid in self._taken else trigger.progress)

        taken = [pid in self._taken for pid in ids]
        waiting = [h for h, t in zip(holds, taken) if not t]
        compared = [s for s in scores if s is not None]
        state = "no-template" if template is None and not captures else "matching"
        status = BoothStatus(state, self.shot_index, self.total, target,
                             max(compared) if compared else 0.0, max(waiting) if waiting else 1.0,
                             bool(captures), [c.indices[0] for c in captures if c.frame is frame], scores, holds,
                             taken, captures)
        if captures and all(taken):  # everyone in the frame has their shot of this target
            self._advance(now, status)
        return status

    def _update_independent(self, now, people, manual, ids, frame):
        """Rule "each", every person at their own pace (see the module docstring)."""
        for pid in list(self._own):
            if pid not in ids:  # left the frame: their pass starts over when they come back
                del self._own[pid]
        captures, scores, holds, taken, targets, indices = [], [], [], [], [], []
        for i, pid in enumerate(ids):
            done = self._progress.setdefault(pid, 0)
            if done >= self.total:
                scores.append(None); holds.append(1.0); taken.append(True); targets.append(None); indices.append(done)
                continue
            target = self.targets[done]
            template = self.templates.get(target)
            score = None
            if template is not None and len(template.people) == 1:
                score = pose_similarity(template.people[0], people[i][0], people[i][1], **self.options_for(target))
            scores.append(score); targets.append(target); indices.append(done)
            if manual:
                captures.append(Capture(frame, [i], [0], score or 0.0, now, target, done))
                self._finish(pid, now)
                holds.append(1.0); taken.append(True)
                continue
            if not self._gates.get(pid, True):  # their headset is not at a shot (welcome, practice, review...)
                self._clear(pid)
                holds.append(0.0); taken.append(False)
                continue
            if now < self._cooldowns.get(pid, 0.0) or score is None:
                holds.append(0.0); taken.append(False)
                continue
            if self.shot_timeout and pid in self._gates:  # only for people paced by a headset session
                since = self._since.get(pid)
                if since is None or since[0] != target:
                    since = self._since[pid] = (target, now)
                    self._best.pop(pid, None)
                best = self._best.get(pid)
                if best is None or score > best[0]:
                    best = self._best[pid] = (score, now, frame, i)
                if now - since[1] >= self.shot_timeout:  # nobody stalls the booth: the best moment so far
                    captures.append(Capture(best[2], [best[3]], [0], best[0], best[1], target, done))
                    self._finish(pid, now)
                    holds.append(1.0); taken.append(True)
                    continue
            own = self._own.get(pid)
            if own is None or own[0] != target:
                own = self._own[pid] = (target, self._make_trigger(target))
            best = own[1].update(now, score, (frame, i), pose=people[i])
            if best is not None:
                best_score, best_time, (best_frame, best_index) = best
                captures.append(Capture(best_frame, [best_index], [0], best_score, best_time, target, done))
                self._finish(pid, now)
                holds.append(1.0); taken.append(True)
            else:
                holds.append(own[1].progress); taken.append(False)
        self.shot_index = min(self._progress.values()) if self._progress else 0
        finished = bool(self._progress) and all(v >= self.total for v in self._progress.values())
        present = [t for t in targets if t is not None]
        if finished:
            state = "done"
        elif present and all(self.templates.get(t) is None for t in present) and not captures:
            state = "no-template"
        else:
            state = "matching"
        compared = [s for s in scores if s is not None]
        waiting = [h for h, t in zip(holds, taken) if not t]
        return BoothStatus(state, self.shot_index, self.total, self.current_target,
                           max(compared) if compared else 0.0, max(waiting) if waiting else 1.0, bool(captures),
                           [c.indices[0] for c in captures if c.frame is frame], scores, holds, taken, captures,
                           targets, indices, dict(self._progress))

    def _finish(self, pid, now):
        self._progress[pid] += 1
        self._cooldowns[pid] = now + self.cooldown_seconds
        self._clear(pid)

    def _advance(self, now, status):
        self.shot_index += 1
        self._next_target()
        self._cooldown_until = now + self.cooldown_seconds
        return status

    def _score(self, template, people):
        """(score, matched indices, per-person scores) for this frame."""
        if not people:
            return 0.0, None, []
        options = self.options_for(self.current_target)
        people = [(p[0], p[1]) for p in people]
        if len(template.people) == 1:
            scores = [pose_similarity(template.people[0], w, v, **options) for w, v in people]
            if self.rule == "any":
                best = max(range(len(people)), key=lambda i: scores[i])
                return scores[best], [best], scores
            return min(scores), list(range(len(people))), scores
        score, matched = match_people(template, people, **options)
        scores = [None] * len(people)
        if matched is not None:
            for t, i in enumerate(matched):
                scores[i] = pose_similarity(template.people[t], *people[i], **options)
        return score, matched, scores


class Countdown:
    """A one-shot timer: start(now) -> due(now) is True once, `seconds` later. Used for the R key."""

    def __init__(self, seconds):
        self.seconds = seconds
        self._at = None

    @property
    def running(self):
        return self._at is not None

    def start(self, now):
        self._at = now + self.seconds

    def cancel(self):
        self._at = None

    def remaining(self, now):
        return max(0.0, self._at - now) if self._at is not None else None

    def due(self, now):
        if self._at is not None and now >= self._at:
            self._at = None
            return True
        return False
