"""Turn a Shot into 3D joints in the reference space.

Every refiner returns a result dict that Unity's PhotoPoseReceiver reads (JsonUtility-friendly):
    {"version": 1, "session", "shot", "total", "stage", "refiner", "target", "frame_time",
     "people": [{"slot", "anchor", "names": [...], "positions": [x, y, z, ...], "bones": [i, j, ...]}]}
positions are in the reference space with Unity axes; bones index into names.

PlaceholderRefiner: MediaPipe world landmarks, placed with the Quest head (or a fixed depth when no
Quest is matched). It exists so the whole loop runs before the EgoExoMoCap model is installed.
EgoExoMoCapRefiner: full-body pose from the EgoExoMoCap inference server (egoexo/server.py).
"""

import itertools

import numpy as np

from .camera import FLIP_Y
from .skeleton import IDX, MP_BONES, MP_NAMES

RESULT_VERSION = 1


def make_result(shot, stage, refiner, people):
    return {
        "version": RESULT_VERSION, "session": shot.session, "shot": shot.index, "total": shot.total,
        "stage": stage, "refiner": refiner, "target": shot.target, "frame_time": shot.frame_time,
        "people": people,
    }


def person_result(slot, anchor, names, positions, bones):
    index = {n: i for i, n in enumerate(names)}
    flat_bones = []
    for a, b in bones:
        if a in index and b in index:
            flat_bones += [index[a], index[b]]
    return {"slot": slot, "anchor": anchor, "names": list(names),
            "positions": np.round(np.asarray(positions, float).reshape(-1), 5).tolist(), "bones": flat_bones}


def quest_head_at(entry, when):
    """The Quest head sample closest to `when` (PC clock), or None."""
    samples = entry.get("samples") or []
    if not samples:
        return None

    def t(s):
        return s["quest_time_on_pc"] if s.get("quest_time_on_pc") is not None else s["pc_time"]

    best = min(samples, key=lambda s: abs(t(s) - when))
    return best if abs(t(best) - when) <= 0.25 else None


class PlaceholderRefiner:
    name = "placeholder"
    stage = "preview"

    def __init__(self, default_depth=2.5, max_assoc_px=250.0):
        self.default_depth = default_depth
        self.max_assoc_px = max_assoc_px

    def refine(self, shot):
        cam = shot.camera
        w, h = shot.size
        # Everyone in the frame is in the photo; people matched to the template come first.
        matched = [i for i in (shot.matched or []) if i < len(shot.people)]
        order = matched + [i for i in range(len(shot.people)) if i not in matched]
        people = [shot.people[i] for i in order]
        labels = [shot.labels[i] if shot.labels and i < len(shot.labels) else f"P{k}" for k, i in enumerate(order)]

        heads = {}
        for slot, entry in sorted(shot.quest.items()):
            sample = quest_head_at(entry, shot.frame_time)
            if sample is not None:
                heads[slot] = np.asarray(sample["position"], float)
        assignment = self._associate(people, heads, cam, w, h)

        results = []
        for k, person in enumerate(people):
            # MediaPipe world axes follow the image (x right, y down, z away); flip y for Unity axes.
            joints_ref_dir = (person.world @ FLIP_Y) @ cam.R.T
            slot = assignment.get(k)
            if slot is not None:
                eyes = (joints_ref_dir[IDX["left_eye"]] + joints_ref_dir[IDX["right_eye"]]) * 0.5
                offset = heads[slot] - eyes
                anchor = "quest-head"
            else:
                hip_px = (person.image[IDX["left_hip"], :2] + person.image[IDX["right_hip"], :2]) * 0.5 * (w, h)
                hip_cam = cam.pixel_ray(*hip_px) * self.default_depth
                offset = cam.camera_to_reference(hip_cam[None])[0]
                anchor = "fixed-depth"
                slot = labels[k]
            results.append(person_result(slot, anchor, MP_NAMES, joints_ref_dir + offset, MP_BONES))
        return make_result(shot, self.stage, self.name, results)

    def _associate(self, people, heads, cam, w, h):
        """person index -> Quest slot, by the pixel distance between eyes and the projected Quest head."""
        if not people or not heads:
            return {}
        eyes_px = [(p.image[IDX["left_eye"], :2] + p.image[IDX["right_eye"], :2]) * 0.5 * (w, h) for p in people]
        projected = {slot: cam.project(pos) for slot, pos in heads.items()}
        slots = [s for s, px in projected.items() if px is not None]
        best, best_cost = {}, None
        for n in range(min(len(people), len(slots)), 0, -1):
            for chosen in itertools.permutations(range(len(people)), n):
                for slot_order in itertools.permutations(slots, n):
                    dists = [np.linalg.norm(eyes_px[i] - projected[s]) for i, s in zip(chosen, slot_order)]
                    if max(dists) > self.max_assoc_px:
                        continue
                    cost = sum(dists)
                    if best_cost is None or cost < best_cost:
                        best, best_cost = dict(zip(chosen, slot_order)), cost
            if best:
                break
        return best


class RefinerSkipped(Exception):
    """A refiner has nothing to add for this shot (logged, the booth carries on)."""


class EgoExoMoCapRefiner:
    """Full-body pose of each Quest wearer from the EgoExoMoCap inference server (GCT600_Server/egoexo/server.py).

    Per shot and per wearer it posts the wearer's Quest head samples around the shot (the model's 3.2 s window ends
    `after` seconds after the photo) and, when the camera pose is calibrated, that person's camera frames for the
    exo branch. Slow (seconds): the ShotWorker runs it after the placeholder, off the capture path.

    Which Quest is which person: with a calibrated camera, by projecting the Quest heads onto the people (as the
    placeholder does); otherwise the only Quest with data goes with a one-person shot, and with two Quests
    `label_slots` (person id -> Quest slot) says who wears which.
    """

    name = "egoexomocap"
    stage = "refined"
    slow = True

    # Re-choosing the shot frame from the whole window (photobooth/reselect.py). Off by default.
    RESELECT_DEFAULTS = {
        "enabled": False,
        "before_frames": 15,   # TUNE: how far before the candidate to look (frames at 30 fps)
        "after_frames": 9,     # TUNE: after the candidate; capped by the window, which ends `after` s past the shot
        "min_gain": 0.0,       # TUNE: a frame must beat the candidate by more than this to replace it
        "require_exo": True,   # head-only ("ego") results invent the limbs: do not re-choose from them
        "fallback_mediapipe": True,  # no <target>.3d.json: use the MediaPipe template turned with the camera
        "align_preview": True,  # show the MediaPipe result (A) and the photo at the re-chosen frame too
        "templates_dir": None,  # default: the booth's templates_dir
    }

    def __init__(self, url="http://127.0.0.1:5070", timeout=60.0, after=0.3, floor_y=0.0, send_frames=True,
                 jpeg_quality=90, label_slots=None, max_assoc_px=250.0, reselect=None, save_window=False,
                 fit_2d_targets=None, fit_2d_min_score=0.3):
        self.url = url.rstrip("/")
        self.timeout, self.after, self.floor_y = float(timeout), float(after), float(floor_y)
        self.send_frames, self.jpeg_quality = bool(send_frames), int(jpeg_quality)
        self.label_slots = label_slots or {"P0": "A", "P1": "B"}
        self._placeholder = PlaceholderRefiner(max_assoc_px=max_assoc_px)
        self.reselect = dict(self.RESELECT_DEFAULTS, **(reselect or {}))
        # Keep every window frame next to the shot (window_egoexomocap_<slot>.json): needed by make_template3d
        # and the offline evaluation; always on while re-choosing.
        self.save_window = bool(save_window) or self.reselect["enabled"]
        # Targets whose result is fitted to the 2D keypoints the model was given (photobooth/fit2d.py): poses the
        # model does not follow (high kicks). Their shot frame is kept (no reselect: the booth's trigger chose it).
        self.fit_2d_targets = set(fit_2d_targets or [])
        self.fit_2d_min_score = float(fit_2d_min_score)

    def refine(self, shot):
        heads = {slot: e["samples"] for slot, e in sorted(shot.quest.items()) if e.get("samples")}
        if not heads:
            raise RefinerSkipped("no Quest head samples in this shot (is a Quest sending on head-A / head-B?)")
        results, notes, chosen, fits = [], [], [], []
        for person, slot, key in self._pairs(shot, heads):
            request = {"shot_time": shot.frame_time, "after": self.after, "quest": heads[slot], "floor_y": self.floor_y,
                       "camera": shot.camera.to_dict() if shot.camera is not None else None,
                       "frames": self._frames(shot, person) if person is not None else [],
                       # The other wearers' heads: the server's PMPose step (--pmpose-url) drops this wearer's joints
                       # hidden behind them before re-detecting the 2D keypoints. Ignored without PMPose.
                       "others": [samples for other, samples in heads.items() if other != slot]}
            if self.save_window:
                request["all_frames"] = True
            answer = self._post(request)
            if not answer.get("ok"):
                notes.append(f"{key}: {answer.get('error')}")
                continue
            notes += [f"{key}: {w}" for w in answer.get("warnings", [])]
            positions = answer["positions"]
            window = answer.get("window")
            if window is not None and shot.directory is not None:
                self._save_window(shot, key, answer)
            anchor = f"egoexomocap-{answer['mode']}"
            target = (shot.target or "").split(":")[-1]  # "manual:side_kick" -> "side_kick"
            fitted = self._fit_2d(shot, person, key, answer, notes) if target in self.fit_2d_targets else None
            if fitted is not None:
                positions, info = fitted
                anchor += "+fit2d"
                fits.append(dict(info, slot=key))
            elif self.reselect["enabled"]:
                positions, choice = self._reselect(shot, key, answer, notes)
                if choice is not None:
                    chosen.append(choice)
            results.append(person_result(key, anchor, answer["names"], positions,
                                         [tuple(b) for b in answer["bones"]]))
        for note in notes:
            import logging
            logging.getLogger("photobooth").warning("egoexomocap %s", note)
        if not results:
            raise RefinerSkipped("no result: " + "; ".join(notes))
        result = make_result(shot, self.stage, self.name, results)
        if fits:
            result["fit2d"] = fits
        if chosen:
            result["reselect"] = chosen
            # One person per shot (rule "each"): the photo and the MediaPipe result can follow the new frame.
            if len(chosen) == 1 and len(results) == 1:
                result["candidate_time"] = chosen[0]["candidate_time"]
                result["selected_time"] = chosen[0]["selected_time"]
        return result

    def _fit_2d(self, shot, person, key, answer, notes):
        """(positions, info) of the shot frame fitted to the model's own 2D keypoints, or None (noted) when the
        server sent none for that frame (head-only, or an older egoexo/server.py)."""
        from .fit2d import fit_to_keypoints
        keypoints = answer.get("keypoints_2d")
        frame = int(answer["frame"])
        if not keypoints or frame >= len(keypoints) or keypoints[frame] is None or shot.camera is None:
            notes.append(f"{key}: fit2d skipped, no 2D keypoints for the shot frame "
                         "(no camera frame, or restart egoexo/server.py)")
            return None
        world = shot.people[person].world if person is not None and person < len(shot.people) else None
        positions, info = fit_to_keypoints(answer["names"], answer["positions"], answer["keypoint_names"],
                                           keypoints[frame]["xy"], keypoints[frame]["score"], shot.camera, world,
                                           self.fit_2d_min_score)
        import logging
        logging.getLogger("photobooth").info(
            "egoexomocap %s: fit to the 2D keypoints, %.0f -> %.0f px (depth from %s)", key,
            info["error_before_px"] or -1, info["error_after_px"] or -1, info["depth_hint"])
        return np.round(positions, 5).reshape(-1).tolist(), info

    def _save_window(self, shot, key, answer):
        import json
        path = shot.directory / f"window_{self.name}_{key}.json"
        path.write_text(json.dumps({"slot": key, "mode": answer["mode"], "names": answer["names"],
                                    "frame": answer["frame"], "shot_time": shot.frame_time, "target": shot.target,
                                    "window": answer["window"]}), encoding="utf-8")

    def _reselect(self, shot, key, answer, notes):
        """(positions to show, log entry or None): the window frame nearest the 3D template around the candidate."""
        from . import reselect
        settings = self.reselect
        window = answer.get("window")
        if window is None:
            notes.append(f"{key}: reselect skipped, the server sent no window (update egoexo/server.py)")
            return answer["positions"], None
        if settings["require_exo"] and answer.get("mode") != "ego+exo":
            notes.append(f"{key}: reselect skipped, head-only result ({answer.get('mode')})")
            return answer["positions"], None
        target = shot.target.split(":", 1)[-1]  # "manual:pose1" -> pose1
        template = reselect.load_template(self._templates_dir(), target, shot.camera, settings["fallback_mediapipe"])
        if template is None:
            notes.append(f"{key}: reselect skipped, no 3D template for {target}")
            return answer["positions"], None
        frames, times = window["positions"], window["times"]
        candidate = int(answer["frame"])
        best, scores = reselect.choose_frame(template, answer["names"], frames, candidate, settings["before_frames"],
                                             settings["after_frames"], settings["min_gain"])
        entry = {"slot": key, "template": template.get("source"), "candidate_frame": candidate, "selected_frame": best,
                 "candidate_time": times[candidate], "selected_time": times[best],
                 "candidate_score": round(scores[candidate], 4), "selected_score": round(scores[best], 4),
                 "range": [min(scores), max(scores)]}
        import logging
        logging.getLogger("photobooth").info(
            "egoexomocap %s: reselect frame %d -> %d (%+.0f ms, score %.3f -> %.3f, template %s)", key, candidate, best,
            (times[best] - times[candidate]) * 1000, scores[candidate], scores[best], template.get("source"))
        return frames[best], entry

    def _templates_dir(self):
        from pathlib import Path
        d = self.reselect.get("templates_dir") or "photobooth/templates"
        d = Path(d)
        return d if d.is_absolute() else Path(__file__).resolve().parent.parent / d

    def _pairs(self, shot, heads):
        """(person index or None, Quest slot, result slot name) per wearer to infer. The result slot matches the
        placeholder's: the Quest slot when the camera pairs them, otherwise the person's id."""
        labels = shot.labels or [f"P{i}" for i in range(len(shot.people))]
        cam = shot.camera
        if cam is not None and cam.pose_calibrated and shot.people:
            at_shot = {}
            for slot, entry in shot.quest.items():
                sample = quest_head_at(entry, shot.frame_time)
                if sample is not None and slot in heads:
                    at_shot[slot] = np.asarray(sample["position"], float)
            w, h = shot.size
            pairs = self._placeholder._associate(shot.people, at_shot, cam, w, h)
            if pairs:
                return [(i, slot, slot) for i, slot in sorted(pairs.items())]
        if len(heads) == 1:
            slot = next(iter(heads))
            if len(shot.people) == 1:
                return [(0, slot, labels[0])]
            return [(None, slot, slot)]  # whose Quest it is is unknown: head-only, no camera frames
        pairs = []
        for i, label in enumerate(labels[:len(shot.people)]):
            slot = self.label_slots.get(label)
            if slot in heads:
                pairs.append((i, slot, label))
        return pairs

    def _frames(self, shot, person_index):
        """This person's camera frames over the model window (exo branch), when the camera pose is calibrated."""
        cam = shot.camera
        if not (self.send_frames and cam is not None and cam.pose_calibrated and shot.clip):
            return []
        import base64
        import cv2
        from .clip import track
        tracked = track(shot.clip, shot.frame_time, shot.people[person_index])
        frames = []
        for (t, bgr, _), person in zip(shot.clip, tracked):
            if person is None:
                continue
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            frames.append({"time": t, "jpeg": base64.b64encode(jpg.tobytes()).decode("ascii"),
                           "landmarks": np.round(person.image, 5).tolist(),
                           "visibility": np.round(person.visibility, 3).tolist()})
        return frames

    def _post(self, request):
        import json
        import urllib.error
        import urllib.request
        data = json.dumps(request).encode("utf-8")
        req = urllib.request.Request(self.url + "/infer", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as answer:
                return json.loads(answer.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:  # the server reports its error as JSON
            try:
                return json.loads(exc.read().decode("utf-8"))
            except ValueError:
                return {"ok": False, "error": f"HTTP {exc.code}"}
        except (urllib.error.URLError, OSError) as exc:
            return {"ok": False, "error": f"server {self.url} unreachable ({exc}); is egoexo.server running?"}


def build_refiners(names, config):
    table = {"placeholder": PlaceholderRefiner, "egoexomocap": EgoExoMoCapRefiner}
    unknown = [n for n in names if n not in table]
    if unknown:
        raise ValueError(f"Unknown refiner(s) {unknown}; choose from {sorted(table)}")
    refiners = []
    for n in names:
        settings = dict(config.get(n, {}))
        if n == "egoexomocap" and settings.get("reselect") is not None:
            settings["reselect"] = dict(settings["reselect"])
            settings["reselect"].setdefault("templates_dir", config.get("templates_dir"))
        refiners.append(table[n](**settings))
    return refiners
