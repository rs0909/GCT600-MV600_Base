"""EgoExoMoCap inference server for the photo booth.

    conda activate egoexomocap
    cd GCT600_Server
    python -m egoexo.server --repo ../../EgoExoMoCap            # http://127.0.0.1:5070

The model and its backbones load once at start; photobooth.app (refiners.EgoExoMoCapRefiner) posts each shot.
Runs in its own conda env (PyTorch) so the booth's MediaPipe env stays untouched; it can also run on another
PC (--host 0.0.0.0) and the booth points its "egoexomocap.url" at it.

Model: the head-only EgoExoMoCap (options/test_egohumans_syn_tracker_1pt.yaml, trained on synthetic FK heads,
whose head frame we can rebuild from the Quest: see convert.py). Needs, inside the repo:
    model_zoo/egohumans_syn_tracker_1pt/model.pth                 (Google Drive, see the repo README)
    third_party/body_models/smplh/neutral/model.npz               (SMPL-H, mano.is.tue.mpg.de)
and for the camera ("exo") branch, optional: without them, or without a calibrated camera pose, the server runs
the ego branch alone (head only) and says so in the result:
    third_party/vitpose_hf/vitpose-base-simple/                   (huggingface: usyd-community/vitpose-base-simple)
    third_party/dinov3_repo/ + checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth   (gated, Meta)

POST /infer (JSON):
    shot_time    PC-clock time of the photo
    after        seconds of data after the shot (the window ends there)
    quest        head samples of the wearer (relay_link.HeadSample.to_dict), covering the window
    floor_y      floor height in the reference space
    camera       photobooth CameraModel dict, or null; "calibrated": true enables the exo branch
    frames       [{"time", "jpeg" (base64), "landmarks" (33 x 3 normalised), "visibility" (33)}] of this person,
                 or [] (exo off)
    all_frames   optional, true: also return every window frame ("window"), so the booth can re-choose the shot
                 frame afterwards (one extra body-model pass, no extra inference)
Returns {"ok", "mode", "names", "positions" (reference space, flat), "frame", "exo_frames", "seconds", "warnings"}
    and with all_frames: "window": {"times": [T PC times], "positions": [T flat lists, like "positions"]}
"""

import argparse
import base64
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import convert

LOG = logging.getLogger("egoexo")
CONFIG = "options/test_egohumans_syn_tracker_1pt.yaml"


# The exo branch's 13 keypoints (vitpose_predictor.COCO_TO_PAPER13 order).
KEYPOINT_NAMES = ["head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
                  "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]

class EgoExoModel:
    def __init__(self, repo, config=CONFIG, exo=True):
        import torch
        self.torch = torch
        self.repo = Path(repo).resolve()
        os.chdir(self.repo)  # the repo's configs use paths relative to its root
        for p in (self.repo, self.repo / "data_prep" / "shared"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from utils import utils_option as option
        from models.select_model import define_Model
        from data_loaders.dataset_nymeria import _build_sparse_head_only, _build_head_trans4x4, _compute_exo_rays
        self._sparse, self._head4x4, self._rays = _build_sparse_head_only, _build_head_trans4x4, _compute_exo_rays

        opt = option.parse(config, is_train=True)
        if not Path(opt["pretrained_model"]).exists():
            raise FileNotFoundError(f"{self.repo / opt['pretrained_model']} is missing (download model_zoo)")
        opt["path"]["pretrained"] = opt["pretrained_model"]
        opt = option.dict_to_nonedict(opt)
        self.model = define_Model(opt)
        self.model.load(test=True)
        self.net = self.model.get_bare_model(self.model.net).eval()
        self.device = self.model.device
        self.window = int(opt["datasets"]["test"]["window_size"])
        assert self.window == convert.WINDOW, self.window
        self.eye_to_head = self._eye_to_head()
        LOG.info("EgoExoMoCap %s on %s; eyes -> head joint offset (left, up, fwd) %s", config, self.device,
                 np.round(self.eye_to_head, 3))

        self.vitpose = self.dino = None
        self.pmpose_url = None    # egoexo/pmpose_server.py, set by --pmpose-url
        self.pmpose_timeout = 300.0
        if exo:
            try:
                from vitpose_predictor import ViTPosePredictor
                from dinov3_encoder import DinoV3Encoder
                self.vitpose = ViTPosePredictor(device=self.device)
                self.dino = DinoV3Encoder(device=self.device)
                LOG.info("Exo branch ready (ViTPose + DINOv3)")
            except Exception as exc:  # missing weights: run the ego branch only
                LOG.warning("Exo branch off (%s: %s)", type(exc).__name__, exc)

    def _eye_to_head(self):
        """Head joint (15) minus the eye midpoint in the SMPL-H rest pose, in (left, up, forward) = SMPL axes."""
        torch = self.torch
        with torch.no_grad():
            body = self.model.bm(pose_body=torch.zeros(1, 63, device=self.device),
                                 root_orient=torch.zeros(1, 3, device=self.device))
        v, j = body.v[0].cpu().numpy(), body.Jtr[0].cpu().numpy()
        eyes = (v[convert.FACE_VERTICES["left_eye"]] + v[convert.FACE_VERTICES["right_eye"]]) / 2
        return j[15] - eyes

    @property
    def exo_ready(self):
        return self.vitpose is not None and self.dino is not None

    def infer(self, request):
        torch = self.torch
        started = time.time()
        warnings = []
        times, shot_frame = convert.window_times(float(request["shot_time"]), float(request.get("after", 0.3)))
        # One extra frame in front: the sparse input is built from frame differences (T-1 rows).
        grid = np.concatenate([[times[0] - 1.0 / convert.FPS], times])
        pos_ref, quat_ref = convert.resample_heads(request["quest"], grid)
        q_times = [convert.sample_time(s) for s in request["quest"]]
        if min(q_times) > grid[0] + 0.2 or max(q_times) < grid[-1] - 0.2:
            warnings.append(f"Quest data covers {min(q_times) - grid[0]:+.2f} .. {max(q_times) - grid[-1]:+.2f} s "
                            "of the window edges; the ends were held")
        floor_z = float(request.get("floor_y", 0.0))  # reference y is world z
        sparse, head4x4, head_pos, head_R = self._head_inputs(request["quest"], grid, floor_z)

        exo_rays = np.zeros((self.window, 39), np.float32)
        dino_cls = np.zeros((self.window, 768), np.float32)
        valid = np.zeros(self.window, bool)
        camera = request.get("camera")
        frames = request.get("frames") or []
        mode = "ego"
        used_pmpose = False
        keypoints = None
        if frames and camera and camera.get("calibrated") and self.exo_ready:
            occlusion = None
            if self.pmpose_url and request.get("pmpose", True):
                # PMPose (egoexo/pmpose_server.py): the wearer's and the other visitors' coarse bodies from their heads.
                others = [self._ego_joints(*self._head_inputs(q, grid, floor_z)[:2])
                          for q in request.get("others") or [] if q]
                occlusion = (self._ego_joints(sparse, head4x4), others)
            exo_rays, dino_cls, valid, keypoints = self._exo(frames, times, camera, head_pos[1:], head_R[1:], occlusion, warnings)
            mode = "ego+exo" if valid.any() else "ego"
            used_pmpose = occlusion is not None
        elif frames:
            warnings.append("exo branch off: " + ("camera pose not calibrated" if not (camera or {}).get("calibrated")
                                                  else "ViTPose/DINOv3 not installed"))

        t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.net({"sparse_input": t(sparse), "exo_rays": t(exo_rays), "dino_cls": t(dino_cls),
                            "bbox_valid": t(valid), "fk": self.model.fk, "body_model": self.model.bm, "betas": None})
            from utils import utils_transform
            pose = torch.cat([out["root_orient"][0], out["pose_body"][0]], dim=-1)          # (T, 132) 6D
            aa = utils_transform.sixd2aa(pose.reshape(-1, 6)).reshape(self.window, -1).float()
            k = shot_frame
            local = self.model.bm(pose_body=aa[k:k + 1, 3:66], root_orient=aa[k:k + 1, :3])
            # Anchor at the head: root translation = head position - head joint of the unplaced body.
            trans = torch.from_numpy(head4x4[k:k + 1, :3, 3]).to(self.device) - local.Jtr[:, 15]
            body = self.model.bm(pose_body=aa[k:k + 1, 3:66], root_orient=aa[k:k + 1, :3], trans=trans)
            joints = body.Jtr[0, :22].cpu().numpy()
            face = body.v[0, list(convert.FACE_VERTICES.values())].cpu().numpy()
            window = self._all_frames(aa, head4x4, times) if request.get("all_frames") else None
        positions = convert.to_reference(np.concatenate([joints, face]))
        answer = {"ok": True, "pmpose": used_pmpose, "mode": mode, "names": convert.OUTPUT_NAMES, "positions": positions.round(5).tolist(),
                  "bones": convert.OUTPUT_BONES, "frame": int(k), "exo_frames": int(valid.sum()),
                  "seconds": round(time.time() - started, 3), "warnings": warnings}
        if window is not None:
            answer["window"] = window
        if keypoints is not None:
            # The exo 2D keypoints per window frame (ViTPose, or PMPose's where it re-detected them; undistorted
            # pixels; null where the frame had no camera picture), names KEYPOINT_NAMES: the booth can fit the
            # 3D joints to them (photobooth/fit2d.py) where the model does not follow them (high kicks).
            kp, score, ok = keypoints
            answer["keypoint_names"] = KEYPOINT_NAMES
            answer["keypoints_2d"] = [{"xy": kp[i].round(1).tolist(), "score": score[i].round(3).tolist()} if ok[i]
                                      else None for i in range(len(ok))]
        return answer

    def _head_inputs(self, quest, grid, floor_z):
        """A Quest head stream resampled on the window grid -> (sparse input, head 4x4 per window frame, head joint
        positions and rotations on the grid), as the model takes them."""
        pos_ref, quat_ref = convert.resample_heads(quest, grid)
        head_pos, head_R = convert.head_joint_poses(pos_ref, quat_ref, self.eye_to_head)
        sparse = self._sparse(convert.floor_normalised(head_pos, floor_z), head_R)          # (T, 18)
        head4x4 = self._head4x4(head_pos[1:], head_R[1:])                                   # (T, 4, 4)
        return sparse, head4x4, head_pos, head_R

    def _ego_joints(self, sparse, head4x4):
        """The coarse body from the head alone (exo branch empty), every window frame: (T, 22, 3) SMPL-H joints in
        the model's world space, placed at the head like the result (PMPose's 'EgoNet' body)."""
        torch = self.torch
        t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.net({"sparse_input": t(sparse), "exo_rays": t(np.zeros((self.window, 39))),
                            "dino_cls": t(np.zeros((self.window, 768))), "bbox_valid": t(np.zeros(self.window, bool)),
                            "fk": self.model.fk, "body_model": self.model.bm, "betas": None})
            from utils import utils_transform
            pose = torch.cat([out["root_orient"][0], out["pose_body"][0]], dim=-1)
            aa = utils_transform.sixd2aa(pose.reshape(-1, 6)).reshape(self.window, -1).float()
            local = self.model.bm(pose_body=aa[:, 3:66], root_orient=aa[:, :3])
            trans = torch.from_numpy(np.ascontiguousarray(head4x4[:, :3, 3])).to(self.device).float() - local.Jtr[:, 15]
            body = self.model.bm(pose_body=aa[:, 3:66], root_orient=aa[:, :3], trans=trans)
            return body.Jtr[:, :22].cpu().numpy().astype(float)

    def _all_frames(self, aa, head4x4, times):
        """Every window frame placed as the shot frame is (head-anchored), for re-choosing the shot frame afterwards
        without running the model again: {"times": T, "positions": T x (names x 3) flat, reference space}."""
        torch = self.torch
        local = self.model.bm(pose_body=aa[:, 3:66], root_orient=aa[:, :3])
        trans = torch.from_numpy(np.ascontiguousarray(head4x4[:, :3, 3])).to(self.device).float() - local.Jtr[:, 15]
        body = self.model.bm(pose_body=aa[:, 3:66], root_orient=aa[:, :3], trans=trans)
        joints = body.Jtr[:, :22].cpu().numpy()
        face = body.v[:, list(convert.FACE_VERTICES.values())].cpu().numpy()
        points = convert.to_reference(np.concatenate([joints, face], axis=1).reshape(-1, 3)).reshape(len(times), -1)
        return {"times": [round(float(t), 4) for t in times], "positions": points.round(5).tolist()}

    def _pmpose(self, occlusion, frames, slots, frame_of, rects, kp, camera, warnings):
        """Replaces the ViTPose keypoints of the window frames in `slots` with PMPose's (egoexo/pmpose_server.py),
        as the team's experiment did for every frame with a box; a frame PMPose flags keeps ViTPose's."""
        import json
        import urllib.request
        wearer, others = occlusion
        R_wc, p_wc = convert.camera_world_pose(camera)
        body = {"camera": {"K": convert.camera_matrix(camera).tolist(), "R_wc": np.asarray(R_wc).tolist(),
                           "t_wc": np.asarray(p_wc).tolist()},
                "frames": [{"jpeg": frames[frame_of[i]]["jpeg"], "wearer": wearer[i].tolist(),
                            "others": [o[i].tolist() for o in others], "bbox": np.asarray(rects[n][0]).tolist(),
                            "kp13": kp[i].tolist()} for n, i in enumerate(slots)]}
        started = time.time()
        try:
            req = urllib.request.Request(self.pmpose_url.rstrip("/") + "/refine", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.pmpose_timeout) as resp:
                answer = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # keep ViTPose's keypoints
            warnings.append(f"pmpose skipped ({type(exc).__name__}: {exc}); ViTPose keypoints kept")
            return
        if not answer.get("ok"):
            warnings.append(f"pmpose failed: {answer.get('error')}; ViTPose keypoints kept")
            return
        changed = 0
        flags = {}
        for i, f in zip(slots, answer["frames"]):
            if f["flag"] is None:
                kp[i] = np.asarray(f["kp13"], np.float32)
                changed += 1
            else:
                flags[f["flag"]] = flags.get(f["flag"], 0) + 1
        LOG.info("PMPose: %d/%d frames re-detected (%s), %d other visitor(s), %.1f s", changed, len(slots),
                 flags or "no flags", len(others), time.time() - started)
        if not others:
            warnings.append("pmpose ran without another visitor's body: nothing can be occluded")

    def _exo(self, frames, times, camera, head_pos, head_R, occlusion=None, warnings=None):
        """ViTPose keypoints + DINOv3 CLS of this person's crop per window frame -> exo rays (training recipe), and the
        keypoints themselves (T x 13 x 2 pixels, T x 13 scores, T valid).
        occlusion: (wearer joints T x 22 x 3, [other visitors' T x 22 x 3]) to re-detect the keypoints with PMPose."""
        import cv2
        n = self.window
        kp = np.zeros((n, 13, 2), np.float32)
        kp_score = np.zeros((n, 13), np.float32)
        cls = np.zeros((n, 768), np.float32)
        valid = np.zeros(n, bool)
        frame_times = np.array([f["time"] for f in frames], float)
        images, rects, crops, slots, frame_of = [], [], [], [], {}
        for i, t in enumerate(times):
            j = int(np.argmin(np.abs(frame_times - t)))
            f = frames[j]
            if abs(frame_times[j] - t) > 1.0 / convert.FPS or not f.get("landmarks"):
                continue
            bgr = cv2.imdecode(np.frombuffer(base64.b64decode(f["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes = convert.person_boxes(f["landmarks"], f["visibility"], rgb.shape[1], rgb.shape[0])
            if boxes is None:
                continue
            images.append(rgb)
            rects.append(boxes[0][None].astype(np.float32))
            crops.append(convert.square_crop(rgb, boxes[1]))
            slots.append(i)
            frame_of[i] = j
        for s in range(0, len(slots), 16):
            part = slice(s, s + 16)
            results = self.vitpose.batch(images[part], rects[part])
            feats = self.dino.batch_cls(crops[part]).float().cpu().numpy()
            for i, r, c in zip(slots[part], results, feats):
                kp[i], kp_score[i], cls[i], valid[i] = r.xy[0], r.scores[0], c, True
        if occlusion is not None and slots:
            self._pmpose(occlusion, frames, slots, frame_of, rects, kp, camera, warnings if warnings is not None else [])
        if camera.get("dist"):  # rays assume a pinhole: undistort the keypoints first
            K, dist = convert.camera_matrix(camera), np.asarray(camera["dist"], float)
            und = cv2.undistortPoints(kp.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K)
            kp = und.reshape(n, 13, 2).astype(np.float32)
        R_wc, p_wc = convert.camera_world_pose(camera)
        rays = self._rays(kp, convert.camera_matrix(camera), np.eye(4, dtype=np.float32),
                          np.repeat(p_wc[None], n, 0), np.repeat(R_wc[None], n, 0), head_pos, head_R, valid)
        return rays, cls, valid, (kp, kp_score, valid)  # keypoints: undistorted pixels, as the rays


def make_app(model):
    from flask import Flask, jsonify, request

    app = Flask("egoexo")

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "exo": model.exo_ready, "device": str(model.device)})

    @app.post("/infer")
    def infer():
        try:
            return jsonify(model.infer(request.get_json(force=True)))
        except Exception as exc:  # report to the booth, keep serving
            LOG.exception("Inference failed")
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[3] / "EgoExoMoCap"),
                        help="EgoExoMoCap repository (default: next to this project)")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5070)
    parser.add_argument("--pmpose-url", help="PMPose service (egoexo/pmpose_server.py, e.g. http://127.0.0.1:5071): "
                        "re-detect the wearer's 2D keypoints under occlusion before the exo rays")
    parser.add_argument("--pmpose-timeout", type=float, default=300.0)
    parser.add_argument("--no-exo", action="store_true", help="ego branch only (no ViTPose / DINOv3)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    model = EgoExoModel(args.repo, args.config, exo=not args.no_exo)
    model.pmpose_url, model.pmpose_timeout = args.pmpose_url, args.pmpose_timeout
    if args.pmpose_url:
        LOG.info("PMPose re-detection on: %s", args.pmpose_url)
    LOG.info("Listening on http://%s:%d", args.host, args.port)
    make_app(model).run(host=args.host, port=args.port, threaded=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
