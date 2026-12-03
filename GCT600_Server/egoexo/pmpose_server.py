"""PMPose service: re-detects a Quest wearer's 2D keypoints under occlusion for the EgoExoMoCap server.

    conda activate pmpose          # torch 2.1 + mmcv 2.1 + mmdet 3.3 + BBoxMaskPose (see egoexo/pmpose/README.md)
    cd GCT600_Server
    python -m egoexo.pmpose_server            # http://127.0.0.1:5071
    python -m egoexo.server --repo ../../EgoExoMoCap --pmpose-url http://127.0.0.1:5071    # (egoexomocap env)

It runs the team's step egoexo/pmpose/vitpose_kp_pmpose.py unchanged (MVE04-generalize-c, variant
2_vitpose_kp_pmpose_all): the wearer's and the other visitors' coarse EgoNet bodies are projected into the webcam,
the wearer joints hidden behind another visitor are dropped, SAM-pose2seg makes the wearer's mask from the rest, and
PMPose-b gives COCO-17 keypoints in the same box ViTPose used; those become EgoExoMoCap's 13 vitpose_kp.
It is a separate process because its packages (torch 2.1, mmcv 2.1) do not fit the EgoExoMoCap environment.
BBoxMaskPose is GPL-3.0: it is installed separately and only imported here.

POST /refine (JSON):
    camera   {"K": 3x3, "R_wc": 3x3 world<-camera (OpenCV axes), "t_wc": 3}   the webcam, in the joints' world space
    frames   [{"jpeg": base64, "wearer": 22x3, "others": [22x3, ...], "bbox": [x0, y0, x1, y1], "kp13": 13x2}]
Returns {"ok", "frames": [{"kp13": 13x2, "score13": 13 or null, "flag": null | "no_prompt" | "empty_mask" |
         "degenerate_crop", "kept": number of wearer joints kept as prompts}], "seconds"}
"""

import argparse
import base64
import logging
import sys
import time
from pathlib import Path

import numpy as np

LOG = logging.getLogger("pmpose")
sys.path.insert(0, str(Path(__file__).resolve().parent / "pmpose"))
import vitpose_kp_pmpose as V  # noqa: E402  (numpy only at import; the models load in load_models)


def refine(request, models):
    import cv2
    cam = request["camera"]
    K = np.asarray(cam["K"], float)
    R_wc, t_wc = np.asarray(cam["R_wc"], float), np.asarray(cam["t_wc"], float)
    T_dev_cam = np.eye(4)  # a fixed webcam: the "device" is the camera itself
    out = []
    for f in request["frames"]:
        bgr = cv2.imdecode(np.frombuffer(base64.b64decode(f["jpeg"]), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        kp = np.asarray(f["kp13"], np.float32)
        r = V.vitpose_kp_pmpose(rgb, np.asarray(f["wearer"], float), [np.asarray(o, float) for o in f.get("others", [])],
                                K, T_dev_cam, t_wc, R_wc, np.asarray(f["bbox"], float), kp, models)
        out.append({"kp13": np.asarray(r["vitpose_kp"], float).round(3).tolist(),
                    "score13": None if r["score13"] is None else np.asarray(r["score13"], float).round(4).tolist(),
                    "flag": r["flag"], "kept": None if r["keep22"] is None else int(np.sum(r["keep22"]))})
    return out


def make_app(models):
    from flask import Flask, jsonify, request

    app = Flask("pmpose")

    @app.get("/health")
    def health():
        return jsonify({"ok": True})

    @app.post("/refine")
    def refine_route():
        started = time.time()
        try:
            frames = refine(request.get_json(force=True), models)
        except Exception as exc:  # report to the EgoExoMoCap server, keep serving
            LOG.exception("PMPose failed")
            return jsonify({"ok": False, "error": f"{type(exc).__name__}: {exc}"}), 500
        seconds = time.time() - started
        changed = sum(1 for f in frames if f["flag"] is None)
        LOG.info("%d frames (%d re-detected) in %.1f s", len(frames), changed, seconds)
        return jsonify({"ok": True, "frames": frames, "seconds": round(seconds, 3)})

    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5071)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bmp-root", help="BBoxMaskPose checkout, when not installed with pip install -e")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    started = time.time()
    models = V.load_models(args.bmp_root, args.device)
    LOG.info("SAM-pose2seg + PMPose-b loaded in %.0f s; listening on http://%s:%d", time.time() - started,
             args.host, args.port)
    make_app(models).run(host=args.host, port=args.port, threaded=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
