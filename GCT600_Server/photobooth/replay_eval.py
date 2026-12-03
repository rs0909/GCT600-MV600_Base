"""Replay recorded sessions (session_log.py) through several capture strategies and score them against hand labels.

    cd GCT600_Server
    python -m photobooth.replay_eval photobooth/recordings/<session> [...] --labels labels.csv --out eval_out
        [--strategies strategies.json] [--templates photobooth/templates]
        [--egoexo-url http://127.0.0.1:5070]   # also re-choose each strategy's frame from the EgoExoMoCap window

Labels CSV (UTF-8, header row; one row per labeller per attempt):
    session,pose,labeller,start,hold,end[,person]
  session  the recording folder name;  pose  the target name (pose1 ...);  labeller  who marked it
  start / hold / end  frame indices ("i" in frames.jsonl = video frame number): the movement starts, the pose
                      is reached (held poses: the middle of the hold; kicks: the top), the movement ends
  person   optional, P0 / P1 (default: the only or left-most person of that frame)

Strategies JSON: a list of {"name", "match": {...overrides of config "match"}, "per_target": {...}}. Without it:
the recorded config's own setting ("current"), "hold", "still", "extreme" (legs) and "depth1" (current trigger,
depth_weight 1.0). Every strategy runs on each labelled attempt from `start - margin` to `end + margin`;
the first shot it decides there is its shot. No shot: the attempt counts as a fallback, and the best-scoring
frame in the attempt stands in (what an operator would take with SPACE).

Outputs in --out:
    attempts.csv   per strategy and attempt: reference hold frame, shot frame, error, fallback, window coverage
    summary.csv    per strategy and pose (and "all"): count, attempts where the person was never seen,
                   median |error|, share within 1/2/3/5/10 frames (unseen = miss), window coverage, fallback share
    cdf.png        share of attempts within k frames, per strategy
    agreement.txt  labeller agreement: median |hold difference| between labellers of the same attempt
"""

import argparse
import copy
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import numpy as np

from .booth import Booth
from .skeleton import PoseTemplate, pose_similarity

LOG = logging.getLogger("photobooth.eval")
SERVER_DIR = Path(__file__).resolve().parent.parent
FPS = 30.0
WINDOW = 96
DEFAULT_STRATEGIES = [
    {"name": "current"},
    {"name": "hold", "match": {"trigger": "hold"}},
    {"name": "still", "match": {"trigger": "still"}},
    {"name": "extreme", "match": {"trigger": "extreme"}},
    {"name": "depth1", "match": {"depth_weight": 1.0}},
]
WITHIN = (1, 2, 3, 5, 10)


# ---- labels ----

@dataclass
class Attempt:
    session: str
    pose: str
    person: str
    labels: dict = field(default_factory=dict)  # labeller -> (start, hold, end)

    @property
    def start(self):
        return min(v[0] for v in self.labels.values())

    @property
    def end(self):
        return max(v[2] for v in self.labels.values())

    @property
    def hold(self):
        """Reference hold frame: the median of the labellers' (a single labeller's own)."""
        return float(median(v[1] for v in self.labels.values()))


def read_labels(path):
    """Attempts from the labels CSV. Rows of the same session, pose and person whose [start, end] overlap are the
    same attempt marked by different labellers."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            start, hold, end = int(row["start"]), int(row["hold"]), int(row["end"])
            if not start <= hold <= end:
                raise ValueError(f"{path}: start <= hold <= end is needed, got {start}, {hold}, {end}")
            rows.append((row["session"], row["pose"], row.get("person") or "", row.get("labeller") or "?",
                         start, hold, end))
    attempts = []
    for session, pose, person, labeller, start, hold, end in rows:
        for a in attempts:
            if (a.session, a.pose, a.person) == (session, pose, person) and start <= a.end and end >= a.start \
                    and labeller not in a.labels:
                a.labels[labeller] = (start, hold, end)
                break
        else:
            attempts.append(Attempt(session, pose, person, {labeller: (start, hold, end)}))
    return attempts


def labeller_agreement(attempts):
    """Median |hold difference| over pairs of labellers of the same attempt, and the number of pairs."""
    diffs = []
    for a in attempts:
        holds = [v[1] for v in a.labels.values()]
        diffs += [abs(x - y) for i, x in enumerate(holds) for y in holds[i + 1:]]
    return (float(median(diffs)) if diffs else None), len(diffs)


# ---- metrics ----

def window_covers(shot_time, start_time, end_time, after_seconds, fps=FPS, window=WINDOW):
    """True when the EgoExoMoCap window of a shot at shot_time holds [start_time, end_time]."""
    after = int(round(after_seconds * fps))
    lo = shot_time - (window - 1 - after) / fps
    hi = shot_time + after / fps
    return lo - 0.5 / fps <= start_time and end_time <= hi + 0.5 / fps


def within_share(errors, k):
    """Share of attempts shot within k frames of the label; an attempt without a frame (None) is a miss."""
    return sum(e is not None and abs(e) <= k for e in errors) / len(errors) if errors else float("nan")


def summarise(rows, ks=WITHIN):
    """Per (strategy, pose) and (strategy, "all") summary dicts from attempt rows."""
    groups = {}
    for r in rows:
        for pose in (r["pose"], "all"):
            groups.setdefault((r["strategy"], pose), []).append(r)
    out = []
    for (strategy, pose), rs in sorted(groups.items()):
        errors = [r["error"] for r in rs]
        found = [abs(e) for e in errors if e is not None]  # None: the person was never seen in the attempt
        entry = {"strategy": strategy, "pose": pose, "attempts": len(rs), "no_frame": len(errors) - len(found),
                 "median_abs_error": float(median(found)) if found else float("nan")}
        for k in ks:
            entry[f"within_{k}"] = round(within_share(errors, k), 3)
        entry["window_coverage"] = round(sum(r["covered"] for r in rs) / len(rs), 3)
        entry["fallback"] = round(sum(r["fallback"] for r in rs) / len(rs), 3)
        out.append(entry)
    return out


# ---- replay ----

def _person_index(frame, person):
    ids = frame["ids"]
    if person and person in ids:
        return ids.index(person)
    return 0 if ids and not person else None


def _head_at(session, slot, t, max_gap=0.25):
    samples = session.heads.get(slot) or []
    if not samples:
        return None

    def when(s):
        return s["quest_time_on_pc"] if s.get("quest_time_on_pc") is not None else s["pc_time"]

    best = min(samples, key=lambda s: abs(when(s) - t))
    return np.asarray(best["position"], float) if abs(when(best) - t) <= max_gap else None


def strategy_booth(config, strategy, pose, template):
    """A one-target Booth with the recorded config and the strategy's overrides."""
    match = dict(config["match"], **strategy.get("match", {}))
    per_target = copy.deepcopy(config.get("per_target") or {})
    if "per_target" in strategy:
        per_target = copy.deepcopy(strategy["per_target"])
    elif strategy.get("match"):
        per_target = {}  # a strategy that changes "match" applies to every pose
    options = {"depth_weight": match["depth_weight"], "min_visibility": match["min_visibility"]}
    return Booth([pose], {pose: template}, match["threshold"], match["hold_seconds"], 0.0, options, "each",
                 match.get("trigger", "peak"), match.get("enter", 0.75), match.get("drop", 0.04),
                 match.get("settle_seconds", 0.4), per_target or None)


def replay_attempt(session, attempt, booth, label_slots, margin=15):
    """(shot frame index or None, best-score frame index, score per frame index) for one strategy and attempt."""
    pid = attempt.person or None
    lo, hi = max(0, attempt.start - margin), min(len(session.frames) - 1, attempt.end + margin)
    slot = label_slots.get(attempt.person or "P0")
    scores, shot = {}, None
    target = booth.targets[0]
    template = booth.templates[target]
    options = booth.options_for(target)
    for i in range(lo, hi + 1):
        frame = session.frames[i]
        k = _person_index(frame, pid)
        if k is None:
            continue
        p = frame["people"][k]
        head = _head_at(session, slot, frame["time"]) if slot else None
        scores[i] = pose_similarity(template.people[0], p.world, p.visibility, **options)
        if shot is not None:
            continue
        status = booth.update(frame["time"], [(p.world, p.visibility, head)], ids=[frame["ids"][k]], frame=i)
        if status.captures:
            shot = status.captures[0].frame
    in_attempt = {i: s for i, s in scores.items() if attempt.start <= i <= attempt.end}
    best = max(in_attempt, key=in_attempt.get) if in_attempt else None
    return shot, best, scores


def egoexo_reselect(session, attempt, shot_index, template3d, settings, infer):
    """Re-choose shot_index from an EgoExoMoCap window built from the recording. infer(request) -> answer dict
    (the server's /infer). Returns the re-chosen frame index (recording frames)."""
    from .reselect import choose_frame
    frame = session.frames[shot_index]
    slot = settings["label_slots"].get(attempt.person or "P0")
    t = frame["time"]
    after = settings.get("after", 0.3)
    quest = session.head_window(slot, t - 3.4, t + after + 0.2) if slot else []
    if not quest:
        return shot_index
    answer = infer({"shot_time": t, "after": after, "quest": quest, "floor_y": settings.get("floor_y", 0.0),
                    "camera": session.meta.get("camera"), "frames": [], "all_frames": True})
    if not answer.get("ok") or "window" not in answer:
        LOG.warning("egoexo: %s", answer.get("error"))
        return shot_index
    window = answer["window"]
    best, _ = choose_frame(template3d, answer["names"], window["positions"], answer["frame"],
                           settings.get("before_frames", 15), settings.get("after_frames", 9),
                           settings.get("min_gain", 0.0))
    return session.frame_index(window["times"][best])


def http_infer(url, timeout=60.0):
    import urllib.request

    def infer(request):
        req = urllib.request.Request(url.rstrip("/") + "/infer", data=json.dumps(request).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as answer:
            return json.loads(answer.read().decode("utf-8"))
    return infer


def evaluate(sessions, attempts, strategies, templates_dir, infer=None, margin=15):
    """Attempt rows (dicts) for every strategy x attempt. sessions: name -> RecordedSession."""
    from .camera import CameraModel
    from .reselect import load_template
    rows = []
    for attempt in attempts:
        session = sessions.get(attempt.session)
        if session is None:
            LOG.warning("No recording for session %s; its labels are skipped", attempt.session)
            continue
        config = session.meta["config"]
        template_path = Path(templates_dir) / f"{attempt.pose}.json"
        if not template_path.exists():
            LOG.warning("No template %s; attempt skipped", template_path)
            continue
        template = PoseTemplate.load(template_path)
        ego = dict(config.get("egoexomocap") or {})
        settings = dict(ego.get("reselect") or {}, label_slots=ego.get("label_slots", {"P0": "A", "P1": "B"}),
                        after=ego.get("after", 0.3), floor_y=ego.get("floor_y", 0.0))
        after = ego.get("after", 0.3)
        template3d = None
        if infer is not None:
            cam = session.meta.get("camera")
            size = session.meta.get("image_size") or [640, 480]
            camera = CameraModel(size[0], size[1], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam.get("dist"),
                                 cam["position"], cam["rotation"], pose_calibrated=cam.get("calibrated", False)) \
                if cam else None
            template3d = load_template(templates_dir, attempt.pose, camera)
        times = session.times
        for strategy in strategies:
            booth = strategy_booth(config, strategy, attempt.pose, template)
            shot, best, _ = replay_attempt(session, attempt, booth, settings["label_slots"], margin)
            fallback = shot is None
            frame = best if fallback else shot
            names = [strategy["name"]]
            frames = [frame]
            if infer is not None and template3d is not None and frame is not None:
                names.append(strategy["name"] + "+reselect")
                frames.append(egoexo_reselect(session, attempt, frame, template3d, settings, infer))
            for name, f in zip(names, frames):
                rows.append({
                    "strategy": name, "session": attempt.session, "pose": attempt.pose,
                    "person": attempt.person or "", "start": attempt.start, "hold": attempt.hold, "end": attempt.end,
                    "shot": f, "error": None if f is None else f - attempt.hold, "fallback": fallback,
                    "covered": f is not None and window_covers(times[f], times[attempt.start], times[attempt.end],
                                                               after),
                })
    return rows


def _camera_fields_ok(meta):
    cam = meta.get("camera")
    return cam is None or all(k in cam for k in ("fx", "fy", "cx", "cy", "position", "rotation"))


def write_outputs(out, rows, attempts, kmax=30):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "attempts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    summary = summarise(rows)
    if summary:
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]))
            w.writeheader()
            w.writerows(summary)
    agreement, pairs = labeller_agreement(attempts)
    (out / "agreement.txt").write_text(
        f"labeller pairs: {pairs}\nmedian |hold difference| (frames): "
        f"{'n/a' if agreement is None else agreement}\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ks = list(range(kmax + 1))
    for strategy in sorted({r["strategy"] for r in rows}):
        errors = [r["error"] for r in rows if r["strategy"] == strategy]
        ax.step(ks, [within_share(errors, k) for k in ks], where="post", label=strategy)
    ax.set_xlabel("|shot - labelled hold| (frames)")
    ax.set_ylabel("share of attempts")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    if rows:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cdf.png")
    plt.close(fig)
    return summary


def main(argv=None):
    from .session_log import load_session
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", help="recorded session folders")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--strategies", help="JSON list of strategies (default: built-in set)")
    parser.add_argument("--templates", default=str(SERVER_DIR / "photobooth/templates"))
    parser.add_argument("--egoexo-url", help="also re-choose each shot from an EgoExoMoCap window")
    parser.add_argument("--margin", type=int, default=15, help="frames replayed before start and after end")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    sessions = {}
    for path in args.sessions:
        s = load_session(path)
        if not _camera_fields_ok(s.meta):
            LOG.warning("%s: camera entry incomplete", path)
        sessions[Path(path).name] = s
    strategies = json.loads(Path(args.strategies).read_text(encoding="utf-8")) if args.strategies \
        else DEFAULT_STRATEGIES
    attempts = read_labels(args.labels)
    rows = evaluate(sessions, attempts, strategies, args.templates,
                    http_infer(args.egoexo_url) if args.egoexo_url else None, args.margin)
    summary = write_outputs(args.out, rows, attempts)
    for s in summary:
        if s["pose"] == "all":
            LOG.info("%-18s n=%d  median |err| %.1f  within 3: %.2f  coverage %.2f  fallback %.2f", s["strategy"],
                     s["attempts"], s["median_abs_error"], s["within_3"], s["window_coverage"], s["fallback"])
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
