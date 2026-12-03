"""Webcam pose in the Quest reference space, from a Quest wearer walking around in front of it.

    cd GCT600_Server
    python avatar_relay.py                      # other terminal; the Quest must send its head (head-A)
    python -m photobooth.calibrate_pose         # do NOT run photobooth.app at the same time (webcam)

One person wears the Quest and walks slowly through the whole booth area for ~25 s: near and far, left and right,
crouching once. Each frame pairs the Quest head position with the middle of the person's ears in the image;
cv2.solvePnPRansac then gives the camera pose, written to camera.json (position, rotation, pose_calibrated)
next to the intrinsics. Then EgoExoMoCap can use the camera ("exo") branch and the placeholder anchors people
at their Quest heads. Without measured intrinsics (calibrate_camera.py) the horizontal field of view is fitted too.

Keys: SPACE solve now (also automatic after --seconds), Q quit without saving.

    python -m photobooth.calibrate_pose --check

checks a saved pose live: the Quest head (red) is projected into the image next to the ears MediaPipe sees
(green), with the pixel error. Q quits; the pose is then also solved from the check alone and compared.
A large error that used to be small means the Quest re-centred its space (recentre, boundary reset): calibrate again.

Every run keeps its pairs (numbers only, no images) in output/calibration/; re-solve one without the camera:

    python -m photobooth.calibrate_pose --solve photobooth/output/calibration/<file>.npz
"""

import argparse
import json
import time

import cv2
import numpy as np

from .app import SERVER_DIR, load_config, open_camera, parse_camera, server_path
from .camera import CameraModel, quat_to_matrix
from .skeleton import IDX

F = np.diag([1.0, -1.0, 1.0])  # reference (left-handed) <-> a right-handed copy, for solvePnP
EAR_BEHIND_EYES = 0.09  # metres from the Quest centre eye back to the middle of the ears
FOV_RANGE = np.arange(20.0, 101.0, 2.0)  # horizontal field of view candidates (degrees) when not measured
LAG_RANGE = np.arange(0.0, 0.53, 0.04)  # webcam latency candidates (s): a frame shows the head this long ago
EDGE_PX = 5  # ears MediaPipe places outside the image (head cut off) are guesses, not measurements


def matrix_to_quat(R):
    """3 x 3 rotation -> (x, y, z, w)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def solve_camera_pose(points_ref, pixels, K, dist=None):
    """Camera pose (position, rotation quaternion of CameraModel.R, inlier mask, rms px) from reference-space
    points and their pixels. CameraModel: x_cv = FLIP_Y R^T (x_ref - position); with x' = F x_ref that is a proper
    rotation, which is what solvePnP solves for."""
    obj = (np.asarray(points_ref, float) @ F.T).reshape(-1, 1, 3)
    img = np.asarray(pixels, float).reshape(-1, 1, 2)
    dist = np.zeros(5) if dist is None or len(dist) == 0 else np.asarray(dist, float)
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(obj, img, K, dist, reprojectionError=12.0, iterationsCount=500,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inliers is None or len(inliers) < 6:
        raise RuntimeError("no consistent camera pose; walk around more (near/far, left/right, crouch)")
    idx = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(obj[idx], img[idx], K, dist, rvec, tvec)
    R_pnp, _ = cv2.Rodrigues(rvec)
    flip_y = np.diag([1.0, -1.0, 1.0])
    R = F @ R_pnp.T @ flip_y          # camera (Unity axes) -> reference
    position = -F @ R_pnp.T @ tvec[:, 0]
    projected, _ = cv2.projectPoints(obj[idx], rvec, tvec, K, dist)
    rms = float(np.sqrt(np.mean(np.sum((projected[:, 0] - img[idx, 0]) ** 2, axis=1))))
    mask = np.zeros(len(obj), bool)
    mask[idx] = True
    return position, matrix_to_quat(R), mask, rms


def intrinsics_for_fov(width, height, hfov_deg):
    fx = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.0]])


def solve_with_fov(points_ref, pixels, width, height, fovs=FOV_RANGE):
    """Fits the field of view as well: the candidate keeping the most pairs (then the lowest rms) wins.
    Returns (hfov, K, position, rotation, inliers, rms)."""
    best = None
    for fov in fovs:
        K = intrinsics_for_fov(width, height, fov)
        try:
            position, rotation, inliers, rms = solve_camera_pose(points_ref, pixels, K)
        except (RuntimeError, cv2.error):
            continue
        key = (int(inliers.sum()), -rms)
        if best is None or key > best[0]:
            best = (key, (float(fov), K, position, rotation, inliers, rms))
    if best is None:
        raise RuntimeError("no consistent camera pose at any field of view; walk around more")
    return best[1]


def ear_points(head_positions, head_rotations):
    fwd = np.array([quat_to_matrix(q)[:, 2] for q in head_rotations]).reshape(-1, 3)
    return np.asarray(head_positions, float).reshape(-1, 3) - EAR_BEHIND_EYES * fwd


def pairs_at_lag(data, lag):
    """(points, pixels) with each frame paired with the head `lag` seconds before it was read. Uses the saved
    30 Hz head stream when there is one (else the head sampled with each frame); drops ears outside the image."""
    times, pixels = np.asarray(data["times"], float), np.asarray(data["pixels"], float)
    w, h = int(data["width"]), int(data["height"])
    want = times - lag
    if "head_times" in data and len(data["head_times"]) > 1:
        ht = np.asarray(data["head_times"], float)
        stream = ear_points(data["head_positions"], data["head_rotations"])
    else:
        ht, stream = times, np.asarray(data["points"], float)
    points = np.stack([np.interp(want, ht, stream[:, k]) for k in range(3)], -1)
    keep = (want >= ht[0]) & (want <= ht[-1])
    keep &= (pixels[:, 0] > EDGE_PX) & (pixels[:, 0] < w - EDGE_PX)
    keep &= (pixels[:, 1] > EDGE_PX) & (pixels[:, 1] < h - EDGE_PX)
    return points[keep], pixels[keep]


def solve_runs(runs, K=None, dist=None, lags=LAG_RANGE, fovs=FOV_RANGE):
    """Best (lag, hfov, K, position, rotation, inliers, rms, points) over latency (and, without K, field of view)
    for one or more runs of the same camera; coarse grid, then a finer one around the best."""
    w, h = int(runs[0]["width"]), int(runs[0]["height"])

    def attempt(lag, fov):
        pairs = [pairs_at_lag(r, lag) for r in runs]
        points = np.concatenate([p for p, _ in pairs])
        pixels = np.concatenate([q for _, q in pairs])
        if len(points) < 12:
            return None
        k = intrinsics_for_fov(w, h, fov) if K is None else K
        try:
            position, rotation, inliers, rms = solve_camera_pose(points, pixels, k, dist)
        except (RuntimeError, cv2.error):
            return None
        return (int(inliers.sum()), -rms), (lag, fov, k, position, rotation, inliers, rms, points)

    def search(lag_values, fov_values):
        best = None
        for lag in lag_values:
            for fov in fov_values:
                found = attempt(float(lag), float(fov))
                if found and (best is None or found[0] > best[0]):
                    best = found
        return best

    fov_values = fovs if K is None else [0.0]
    best = search(lags, fov_values)
    if best is None:
        raise RuntimeError("no consistent camera pose; walk around more (near/far, left/right, crouch)")
    lag, fov = best[1][0], best[1][1]
    fine_lags = np.arange(max(0.0, lag - 0.04), lag + 0.041, 0.01)
    fine_fovs = np.arange(fov - 2, fov + 2.1, 1.0) if K is None else [0.0]
    finer = search(fine_lags, fine_fovs)
    return (finer if finer and finer[0] > best[0] else best)[1]


def describe(points, inliers):
    """Spread of the used head positions: a pose from a small or flat cloud is unreliable."""
    p = np.asarray(points)[inliers]
    lo, hi = p.min(0), p.max(0)
    return (f"{inliers.sum()}/{len(inliers)} pairs used ({100 * inliers.mean():.0f}%), heads span "
            f"x {hi[0] - lo[0]:.2f} m, y {hi[1] - lo[1]:.2f} m, z {hi[2] - lo[2]:.2f} m")


def yaw_of(rotation):
    f = quat_to_matrix(rotation)[:, 2]
    return float(np.degrees(np.arctan2(f[0], f[2])))


def save_pairs(kind, data):
    folder = server_path("photobooth/output/calibration")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{kind}.npz"
    np.savez(path, **{k: np.asarray(v) for k, v in data.items()})
    return path


def load_pairs(path):
    data = dict(np.load(path))
    return data


def solve_pairs(data, camera_data, keep_intrinsics=False, hfov=None):
    """Solves a pose from one run (a dict) or several runs of the same camera (a list). The webcam latency is
    fitted; measured intrinsics (calibrate_camera.py writes rms_px) are kept, otherwise the field of view is
    fitted too (keep_intrinsics: keep the saved ones anyway, e.g. for a second Quest's slot pose; hfov: use this
    horizontal field of view, degrees, e.g. one known from measuring the room: a run with little depth cannot
    tell a narrow far camera from a wide near one). Returns a dict for camera.json plus a summary line."""
    runs = data if isinstance(data, (list, tuple)) else [data]
    w, h = int(runs[0]["width"]), int(runs[0]["height"])
    keep = camera_data.get("rms_px") is not None or (keep_intrinsics and camera_data.get("width") == w and
                                                     camera_data.get("height") == h)
    if hfov:
        lag, _, K, position, rotation, inliers, rms, points = solve_runs(runs, intrinsics_for_fov(w, h, float(hfov)))
        fitted = True
    elif keep and camera_data.get("fx") is not None:
        sx, sy = w / camera_data["width"], h / camera_data["height"]
        K = np.array([[camera_data["fx"] * sx, 0, camera_data["cx"] * sx],
                      [0, camera_data["fy"] * sy, camera_data["cy"] * sy], [0, 0, 1.0]])
        lag, _, K, position, rotation, inliers, rms, points = solve_runs(runs, K, camera_data.get("dist"))
        fitted = False
    else:
        lag, _, K, position, rotation, inliers, rms, points = solve_runs(runs)
        fitted = True
    fov = float(np.degrees(2 * np.arctan(w / 2 / K[0, 0])))
    result = {"position": np.round(position, 4).tolist(), "rotation": np.round(rotation, 6).tolist(),
              "pose_calibrated": True, "pose_rms_px": round(rms, 2), "pose_pairs": int(inliers.sum()),
              "pose_pairs_fraction": round(float(inliers.mean()), 3), "camera_latency_s": round(float(lag), 3)}
    if fitted:
        result.update({"width": w, "height": h, "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
                       "cy": float(K[1, 2]), "dist": [], "hfov_deg_fitted": round(fov, 1)})
    summary = (f"camera at {np.round(position, 2)} (reference), {position[1]:.2f} m high, "
               f"yaw {yaw_of(rotation):+.0f} deg, hfov {fov:.0f} deg{' (fixed)' if hfov else ' (fitted)' if fitted else ''}, "
               f"latency {lag:.2f} s, rms {rms:.1f} px; {describe(points, inliers)}")
    return result, summary


def collect(args, cfg, camera_file):
    """Runs the webcam + MediaPipe loop. Returns the pairs (and, with --check, the errors) or None on quit."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from .relay_link import HeadChannel
    from .shot import DetectedPerson, select_people

    relay = cfg["relay"]
    head = HeadChannel(relay["host"], relay["port"], relay["head_channels"][args.slot],
                       history_seconds=max(120.0, args.seconds + 30.0)).start()
    lag = float(json.loads(camera_file.read_text(encoding="utf-8")).get("camera_latency_s", 0.0)) \
        if camera_file.exists() else 0.0
    detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(SERVER_DIR / "models/pose_landmarker_heavy.task")),
        num_poses=2))
    cap = open_camera(cfg["camera"], cfg.get("camera_size"))
    data = {"times": [], "points": [], "pixels": [], "head_position": [], "head_rotation": [], "people": [],
            "errors": []}
    started, camera, quit_ = time.time(), None, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            if camera is None:
                camera = CameraModel.load(camera_file, w, h)
                own = (json.loads(camera_file.read_text(encoding="utf-8")).get("slots") or {}).get(args.slot) \
                    if args.check and getattr(args, "slot_pose", False) and camera_file.exists() else None
                if own:  # the slot's own pose: its Quest still sends raw coordinates
                    camera = CameraModel(camera.width, camera.height, camera.fx, camera.fy, camera.cx, camera.cy,
                                         camera.dist, own["position"], own["rotation"], camera.source + f" slot {args.slot}",
                                         True, camera.latency)
                data["width"], data["height"] = w, h
                if args.check and not camera.pose_calibrated:
                    print(f"{camera_file} has no calibrated pose yet; run without --check first")
                    return None
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            found = [DetectedPerson.from_mediapipe(a, b) for a, b in
                     zip(result.pose_landmarks or [], result.pose_world_landmarks or [])]
            kept = [found[i] for i in select_people(found, 1, w, h)]
            sample = head.latest(max_age=0.1)
            if kept and sample is not None:
                p = kept[0]
                ears = (p.image[IDX["left_ear"], :2] + p.image[IDX["right_ear"], :2]) / 2 * (w, h)
                if min(p.visibility[IDX["left_ear"]], p.visibility[IDX["right_ear"]]) > 0.3 or \
                        p.visibility[IDX["nose"]] > 0.5:
                    fwd = quat_to_matrix(sample.rotation)[:, 2]
                    point = np.asarray(sample.position, float) - EAR_BEHIND_EYES * fwd
                    data["times"].append(time.time())
                    data["points"].append(point)
                    data["pixels"].append(ears)
                    data["head_position"].append(sample.position)
                    data["head_rotation"].append(sample.rotation)
                    data["people"].append(len(found))
                    cv2.circle(frame, (int(ears[0]), int(ears[1])), 6, (0, 255, 0), -1)
                    if args.check:
                        # The frame shows the head camera_latency_s ago.
                        shown_at = data["times"][-1] - lag
                        near, _ = head.window(shown_at - 0.05, shown_at + 0.05)
                        if near:
                            s = min(near, key=lambda n: abs(n.pc_time - shown_at))
                            point = ear_points([s.position], [s.rotation])[0]
                        projected = camera.project(point)
                        if projected is not None and np.all(np.abs(projected) < 1e5):
                            cv2.circle(frame, (int(projected[0]), int(projected[1])), 6, (0, 0, 255), -1)
                            cv2.line(frame, (int(ears[0]), int(ears[1])),
                                     (int(projected[0]), int(projected[1])), (0, 0, 255), 1)
                        data["errors"].append(np.inf if projected is None else float(np.linalg.norm(projected - ears)))
            left = args.seconds - (time.time() - started)
            status = "Quest OK" if sample is not None else "NO QUEST HEAD DATA (relay / head channel?)"
            if len(found) > 1:
                status += f"   {len(found)} PEOPLE IN VIEW"
            if args.check:
                recent = data["errors"][-30:]
                text = f"error {np.median(recent):6.1f} px (median of last {len(recent)})" if recent else \
                    "stand in view with the Quest on"
                text += f"   {status}   Q quits"
            else:
                text = f"{len(data['points'])} pairs   {max(0, left):4.1f} s   {status}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Camera pose calibration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                quit_ = not args.check
                break
            if not args.check and (key == ord(" ") or left <= 0):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if data["times"]:
            stream, _ = head.window(data["times"][0] - 2.0, time.time())
            data["head_times"] = [s.pc_time for s in stream]
            data["head_positions"] = [s.position for s in stream]
            data["head_rotations"] = [s.rotation for s in stream]
        head.stop()
    if quit_:
        print("Quit, nothing saved")
        return None
    return data


def shared_camera(camera_data, w, h):
    """The calibrated camera (slot A's space) from camera.json data, at w x h."""
    cw, ch = camera_data.get("width", w), camera_data.get("height", h)
    sx, sy = w / cw, h / ch
    return CameraModel(w, h, camera_data["fx"] * sx, camera_data["fy"] * sy, camera_data["cx"] * sx,
                       camera_data["cy"] * sy, camera_data.get("dist"), camera_data["position"],
                       camera_data["rotation"], pose_calibrated=True)


def yaw_matrix(degrees):
    a = np.radians(degrees)
    return np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])


def solve_slot(runs, camera_data, lags=LAG_RANGE, inlier_px=15.0):
    """Another Quest's own webcam pose, from the shared (slot A) camera: every Quest's floor-level tracking space
    differs from slot A's only by a turn about the vertical and a shift, so only those (yaw, x, y, z) are fitted,
    with the camera's intrinsics, height and tilt kept from slot A. Each pair asks that the head, moved into A's
    space, lies on the camera ray through its ears (linear in the shift for a given yaw); yaw and the webcam
    latency are searched. Far more robust than a free camera solve on a short run.
    Returns (dict for camera.json "slots", summary line)."""
    w, h = int(runs[0]["width"]), int(runs[0]["height"])
    cam = shared_camera(camera_data, w, h)
    C, Rc = cam.position, cam.R
    flip = np.diag([1.0, -1.0, 1.0])  # OpenCV camera axes (y down) <-> Unity camera axes (y up)

    def prepared(lag):
        pairs = [pairs_at_lag(r, lag) for r in runs]
        pts = np.concatenate([p for p, _ in pairs])
        px = np.concatenate([q for _, q in pairs])
        d = np.stack([(px[:, 0] - cam.cx) / cam.fx, (px[:, 1] - cam.cy) / cam.fy, np.ones(len(px))], -1)
        d = (d @ flip.T) @ Rc.T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return pts, px, d

    def fit(pts, px, d, yaw):
        R = yaw_matrix(yaw)
        q = pts @ R.T
        proj = np.eye(3)[None] - d[:, :, None] * d[:, None, :]          # projectors off each ray
        use = np.ones(len(q), bool)
        for _ in range(4):
            A = proj[use].sum(0)
            b = -np.einsum("nij,nj->i", proj[use], q[use] - C)
            t = np.linalg.solve(A, b)
            p_cam = (q + t - C) @ Rc @ flip.T                               # OpenCV camera axes
            ok = p_cam[:, 2] > 0.05
            uv = np.where(ok[:, None], np.stack([cam.fx * p_cam[:, 0] / np.maximum(p_cam[:, 2], 1e-3) + cam.cx,
                                                 cam.fy * p_cam[:, 1] / np.maximum(p_cam[:, 2], 1e-3) + cam.cy], -1),
                          np.inf)
            err = np.linalg.norm(uv - px, axis=1)
            limit = max(inlier_px, 3.0 * np.median(err[np.isfinite(err)])) if np.isfinite(err).any() else inlier_px
            new = err < limit
            if new.sum() < 6 or (new == use).all():
                break
            use = new
        inl = err < inlier_px
        rms = float(np.sqrt(np.mean(err[inl] ** 2))) if inl.any() else np.inf
        return (int(inl.sum()), -rms), (yaw, t, inl, rms)

    best = None
    cache = {}
    for lag in lags:
        cache[lag] = prepared(float(lag))
        if len(cache[lag][0]) < 12:
            continue
        for yaw in np.arange(0.0, 360.0, 2.0):
            found = fit(*cache[lag], yaw)
            if best is None or found[0] > best[0]:
                best = found + (float(lag),)
    if best is None:
        raise RuntimeError("too few pairs; walk around more in view with the Quest on")
    _, (yaw0, _, _, _), lag0 = best
    for lag in np.arange(max(0.0, lag0 - 0.04), lag0 + 0.041, 0.01):
        data = prepared(float(lag))
        if len(data[0]) < 12:
            continue
        for yaw in np.arange(yaw0 - 2.0, yaw0 + 2.01, 0.25):
            found = fit(*data, yaw)
            if found[0] > best[0]:
                best = found + (float(lag),)
    _, (yaw, t, inl, rms), lag = best
    R = yaw_matrix(yaw)
    position = R.T @ (C - t)             # the webcam in this slot's own tracking space
    rotation = matrix_to_quat(R.T @ Rc)
    result = {"position": np.round(position, 4).tolist(), "rotation": np.round(rotation, 6).tolist(),
              "pose_rms_px": round(rms, 2), "pose_pairs": int(inl.sum()), "pose_pairs_fraction": round(float(inl.mean()), 3),
              "camera_latency_s": round(lag, 3), "to_shared": {"yaw_deg": round(float(yaw), 2),
                                                               "shift": np.round(t, 4).tolist()}}
    summary = (f"camera at {np.round(position, 2)} (this Quest's space), {position[1]:.2f} m high; this space = shared "
               f"turned {yaw:+.1f} deg and shifted {np.round(t, 2)}; latency {lag:.2f} s, rms {rms:.1f} px; "
               f"{int(inl.sum())}/{len(inl)} pairs used ({inl.mean() * 100:.0f}%)")
    return result, summary


SLOT_KEYS = ("position", "rotation", "pose_rms_px", "pose_pairs", "pose_pairs_fraction", "camera_latency_s",
             "to_shared")


def store_result(camera_data, result, slot):
    """Slot A: the camera pose (and fitted intrinsics) itself, the shared reference space. Another slot: its own
    pose under "slots" (where the webcam is in that Quest's tracking space), the rest untouched."""
    if slot == "A":
        camera_data.update(result)
        # The other Quests' spaces relate to slot A's by their boundaries, not by the webcam: after a new webcam
        # pose (moved or re-aimed webcam) their own poses follow from the saved relation, without walking again.
        C, Rc = np.asarray(result["position"], float), quat_to_matrix(result["rotation"])
        for other, entry in (camera_data.get("slots") or {}).items():
            rel = entry.get("to_shared")
            if not rel:
                continue
            R, t = yaw_matrix(rel["yaw_deg"]), np.asarray(rel["shift"], float)
            entry["position"] = np.round(R.T @ (C - t), 4).tolist()
            entry["rotation"] = np.round(matrix_to_quat(R.T @ Rc), 6).tolist()
            entry["derived"] = time.strftime("%Y-%m-%d %H:%M:%S") + " from slot A's new pose and the saved relation"
            print(f"Slot {other}: own pose updated from the new camera pose (its Quest's boundary must be unchanged)")
        return
    entry = {k: result[k] for k in SLOT_KEYS if k in result}
    entry["calibrated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    camera_data.setdefault("slots", {})[slot] = entry


def slot_pose(camera_data, slot):
    """camera.json data with the slot's own pose in place of the shared one (or the shared one for slot A)."""
    own = (camera_data.get("slots") or {}).get(slot)
    if slot == "A" or not own:
        return camera_data
    return dict(camera_data, position=own["position"], rotation=own["rotation"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(server_path("photobooth/config.json")))
    parser.add_argument("--slot", default="A", help="Quest slot whose head is used (head channel). Slot A sets the "
                        "camera pose (the shared reference space); another slot is saved under \"slots\" in "
                        "camera.json for that Quest's own room alignment (Copy Webcam Calibration in Unity)")
    parser.add_argument("--slot-pose", action="store_true",
                        help="with --check: compare with the slot's own pose (its Quest still sends its raw "
                             "coordinates: no slot calibration in its build yet) instead of the shared one")
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--hfov", type=float, help="horizontal field of view in degrees instead of fitting it (slot A; e.g. found from tape measurements); a run with little depth cannot tell a narrow far camera from a wide near one")
    parser.add_argument("--check", action="store_true", help="show the saved pose against the live image")
    parser.add_argument("--solve", metavar="NPZ", nargs="+",
                        help="re-solve saved runs of the same camera together (no camera needed)")
    parser.add_argument("--save", action="store_true", help="with --solve: write the result into camera.json")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    camera_file = server_path(cfg["camera_file"])
    camera_data = json.loads(camera_file.read_text(encoding="utf-8")) if camera_file.exists() else {}

    shared = args.slot == "A"
    if args.solve:
        runs = [load_pairs(path) for path in args.solve]
        result, summary = solve_pairs(runs, camera_data, hfov=args.hfov) if shared else solve_slot(runs, camera_data)
        print(summary)
        if args.save:
            store_result(camera_data, result, args.slot)
            camera_file.write_text(json.dumps(camera_data, indent=1), encoding="utf-8")
            print(f"Saved {camera_file}" + ("" if shared else f" (slot {args.slot})"))
        return 0

    data = collect(args, cfg, camera_file)
    if data is None:
        return 1
    if len(data["points"]) == 0:
        print("No pairs: nobody in view with the Quest on?")
        return 1
    path = save_pairs("check" if args.check else "calibration", data)

    if args.check:
        errors = np.asarray(data["errors"])
        finite = errors[np.isfinite(errors)]
        print(f"{len(errors)} frames, median error {np.median(finite) if len(finite) else float('nan'):.1f} px, "
              f"{len(errors) - len(finite)} with the head behind the camera  (pairs: {path})")
        saved = slot_pose(camera_data, args.slot) if args.slot_pose else camera_data
        print(f"saved:            camera at {np.round(saved.get('position', [0, 0, 0]), 2)}, "
              f"yaw {yaw_of(saved.get('rotation', [0, 0, 0, 1])):+.0f} deg"
              f"{f' (slot {args.slot} own pose)' if args.slot_pose else ' (shared reference space)'}")
        if len(data["points"]) >= 30:
            try:
                _, summary = solve_pairs(data, camera_data, keep_intrinsics=True)
                print(f"from this check:  {summary}")
            except RuntimeError as exc:
                print(f"from this check:  {exc}")
        return 0

    if len(data["points"]) < 30:
        print(f"Only {len(data['points'])} pairs: is the Quest sending its head on "
              f"'{cfg['relay']['head_channels'][args.slot]}'?  (pairs: {path})")
        return 1
    if not shared and not camera_data.get("pose_calibrated"):
        print("Calibrate slot A first: its pose is the shared reference space the other slots are related to.")
        return 1
    try:
        result, summary = solve_pairs(data, camera_data, hfov=args.hfov) if shared else solve_slot([data], camera_data)
    except RuntimeError as exc:
        print(f"{exc}  (pairs: {path})")
        return 1
    if not camera_data:
        camera_data = {"width": int(data["width"]), "height": int(data["height"])}
    store_result(camera_data, result, args.slot)
    camera_file.write_text(json.dumps(camera_data, indent=1), encoding="utf-8")
    print(f"Saved {camera_file}{'' if shared else f' (slot {args.slot})'}: {summary}  (pairs: {path})")
    if not shared:
        print(f"Next: Unity > Tools > Quest VR > Copy Webcam Calibration, build, install. Quest {args.slot} then "
              f"sends in slot A's space; check with --check --slot {args.slot}.")
    if result["pose_pairs_fraction"] < 0.6:
        print("Warning: many pairs did not fit. Was someone else in view, or did the Quest lose tracking?")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
