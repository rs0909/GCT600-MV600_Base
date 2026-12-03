"""Make a target's 3D template (<templates_dir>/<target>.3d.json) from a shot of the expert wearing a Quest.

How to record one:
  1. Run the booth with the EgoExoMoCap server and its window kept: config "egoexomocap": {"save_window": true}
     (on anyway while "reselect" is enabled). The camera pose should be calibrated so the exo branch runs.
  2. The expert, wearing the Quest of slot A (or B), strikes the target pose in front of the webcam and is shot
     (automatically, or SPACE). Held poses: in the middle of the hold. Kicks: the trigger's frame, or pick the
     frame here with --offset.
  3. Turn the shot into the template:

    cd GCT600_Server
    python -m photobooth.make_template3d photobooth/output/<session>/shot_1_P0            # the shot frame
    python -m photobooth.make_template3d photobooth/output/<session>/shot_3_P0 --offset -4  # 4 frames earlier
    python -m photobooth.make_template3d <shot dir> --list    # score each window frame against the current
                                                              # MediaPipe template, to find the right frame

The target comes from the shot (shot.json "target"; "manual:pose1" -> pose1) unless --target is given.
An existing template is moved to templates/backup first.
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from .reselect import save_template, similarity_3d, template_path

SERVER_DIR = Path(__file__).resolve().parent.parent


def read_window(shot_dir, slot=None):
    """The saved EgoExoMoCap window of a shot (window_egoexomocap_<slot>.json); the only one when slot is None."""
    files = sorted(Path(shot_dir).glob("window_egoexomocap_*.json"))
    if slot is not None:
        files = [f for f in files if f.stem.endswith("_" + slot)]
    if not files:
        raise FileNotFoundError(f"{shot_dir}: no window_egoexomocap_*.json (run the booth with "
                                f"\"egoexomocap\": {{\"save_window\": true}})")
    if len(files) > 1:
        raise ValueError(f"{shot_dir}: several wearers ({', '.join(f.stem for f in files)}); pass --slot")
    return json.loads(files[0].read_text(encoding="utf-8"))


def template_from_window(window, offset=0, name=""):
    frame = window["frame"] + int(offset)
    count = len(window["window"]["positions"])
    if not 0 <= frame < count:
        raise ValueError(f"frame {frame} is outside the window (0..{count - 1})")
    return {"name": name, "source": "egoexomocap", "names": window["names"],
            "positions": window["window"]["positions"][frame], "mode": window.get("mode"),
            "frame_time": window["window"]["times"][frame], "made": time.strftime("%Y-%m-%d %H:%M:%S")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shot", help="shot folder (photobooth/output/<session>/shot_N...)")
    parser.add_argument("--target", help="template name (default: the shot's target)")
    parser.add_argument("--slot", help="wearer slot or person id when the shot has several")
    parser.add_argument("--offset", type=int, default=0, help="frames from the shot frame (negative = earlier)")
    parser.add_argument("--templates", default=str(SERVER_DIR / "photobooth/templates"))
    parser.add_argument("--list", action="store_true", help="print each window frame's score against the current "
                        "3D template (or the MediaPipe one turned with the shot's camera) and stop")
    args = parser.parse_args(argv)

    shot_dir = Path(args.shot)
    info = json.loads((shot_dir / "shot.json").read_text(encoding="utf-8"))
    target = args.target or str(info["target"]).split(":", 1)[-1]
    window = read_window(shot_dir, args.slot)
    if window.get("mode") != "ego+exo":
        print(f"warning: this result is {window.get('mode')!r} (head only): its arms and legs are the model's "
              "guess. Calibrate the camera pose and install the exo branch for a real template.", file=sys.stderr)

    if args.list:
        from .camera import CameraModel
        from .reselect import load_template
        cam = info.get("camera")
        camera = CameraModel(cam["width"], cam["height"], cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam.get("dist"),
                             cam["position"], cam["rotation"], pose_calibrated=cam.get("calibrated", False)) \
            if cam else None
        reference = load_template(args.templates, target, camera)
        if reference is None:
            print(f"No template for {target} to compare with", file=sys.stderr)
            return 1
        for i, positions in enumerate(window["window"]["positions"]):
            mark = "  <- shot" if i == window["frame"] else ""
            print(f"{i - window['frame']:+4d}  {similarity_3d(reference, window['names'], positions):.3f}{mark}")
        return 0

    template = template_from_window(window, args.offset, target)
    path = template_path(args.templates, target)
    if path.exists():
        backup = path.parent / "backup"
        backup.mkdir(exist_ok=True)
        shutil.move(str(path), str(backup / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    save_template(path, template)
    print(f"Saved {path} from {shot_dir} (frame {window['frame'] + args.offset}, {window.get('mode')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
