"""Webcam intrinsics from a printed checkerboard; writes fx, fy, cx, cy, dist into camera.json.

    cd GCT600_Server
    python -m photobooth.calibrate_camera --cols 9 --rows 6 --square 0.025

cols/rows count INNER corners (a 10 x 7 squares board has 9 x 6). Show the board at different
angles and distances; SPACE keeps a view when the corners are found, C calibrates (10+ views),
Q quits. The camera pose fields (position, rotation) already in camera.json are kept.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .app import DEFAULT_CONFIG, open_camera, parse_camera, server_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="0")
    parser.add_argument("--size", default="x".join(map(str, DEFAULT_CONFIG["camera_size"] or [])),
                        help="capture size WxH, as the booth uses it (config \"camera_size\"); empty: driver default")
    parser.add_argument("--cols", type=int, default=9, help="inner corners per row")
    parser.add_argument("--rows", type=int, default=6, help="inner corners per column")
    parser.add_argument("--square", type=float, default=0.025, help="square size in metres")
    parser.add_argument("--out", default="photobooth/camera.json")
    args = parser.parse_args(argv)

    pattern = (args.cols, args.rows)
    board = np.zeros((args.cols * args.rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    cap = open_camera(args.camera, [int(v) for v in args.size.split("x")] if args.size else None)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera} (close the photo booth / server_pose.py first)")
    object_points, image_points, size = [], [], None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            found, corners = cv2.findChessboardCorners(gray, pattern, None)
            view = frame.copy()
            if found:
                cv2.drawChessboardCorners(view, pattern, corners, found)
            cv2.putText(view, f"views: {len(image_points)}  SPACE keep  C calibrate  Q quit", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if found else (0, 0, 255), 2)
            cv2.imshow("Calibrate camera", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return 1
            if key == ord(" ") and found:
                object_points.append(board)
                image_points.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
            if key == ord("c"):
                if len(image_points) < 10:
                    print(f"Need at least 10 views, have {len(image_points)}")
                    continue
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    rms, K, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    out = server_path(args.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    data.update({"width": size[0], "height": size[1], "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
                 "dist": dist.ravel().tolist(), "rms_px": rms})
    data.setdefault("position", [0, 0, 0])
    data.setdefault("rotation", [0, 0, 0, 1])
    Path(out).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"Saved {out}: rms {rms:.3f} px (under ~0.5 is good), fx {K[0, 0]:.1f} fy {K[1, 1]:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
