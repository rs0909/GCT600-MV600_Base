"""Booth target templates from an instructor's motion capture (FBX), instead of striking the pose in front of the webcam.

The public KCISA "2019 taekwondo poomsae 3D motion capture" (Taegeuk 1-8, FBX, KOGL type 1: attribution) has the
target moves performed by an instructor. This picks one frame, turns the skeleton so it stands as a participant does
in front of the webcam, and saves it in the booth's template format (MediaPipe world landmarks, photobooth/skeleton.py),
with a render of the instructor character from the same view as the reference photo (<target>.jpg).

    cd GCT600_Server
    # find the moves in a poomsae (punches, face blocks, side kicks; times and FBX frame numbers)
    python -m photobooth.mocap_template scan <Taeguek05.fbx>
    # make a template from one frame
    python -m photobooth.mocap_template make <Taeguek01.fbx> --frame 853 --target punch
    python -m photobooth.mocap_template make <Taeguek05.fbx> --frame 1681 --target side_kick --facing kick
    # only re-render the demonstration clip <target>.mp4 (make renders it too), e.g. longer before the pose
    python -m photobooth.mocap_template clip <Taeguek05.fbx> --frame 1681 --target side_kick --facing kick --before 1.4

make also writes <target>.mp4: the instructor performing the move from the same view, which the booth serves at
http://<PC>:5000/demo/<target>.mp4 and the Quest's booth guide loops until the move is shot (PhotoBoothDemoVideo).

--facing: body (default) = the pelvis faces the webcam; kick = the kicking leg points sideways in the image with the
chest towards the webcam (a side kick as seen from the front); chest = the shoulders face the webcam. --yaw turns the
view further (degrees, + = the camera moves to the performer's left). --mirror swaps left and right (other leg/arm).
The old template moves to templates/backup. Restart photobooth.app afterwards: it loads the templates when it starts.
Blender (4.x) does the FBX work: --blender, else $BLENDER, else C:/Program Files/Blender Foundation/*/blender.exe.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from .app import PACKAGE_DIR, load_config, server_path
from .skeleton import MP_NAMES, IDX, PoseTemplate, pose_similarity

BLENDER_DIR = PACKAGE_DIR / "blender"
UP = np.array([0.0, 0.0, 1.0])  # Blender world: Z up


def find_blender(explicit=None):
    for c in [explicit, os.environ.get("BLENDER")] + sorted(
            glob.glob("C:/Program Files/Blender Foundation/*/blender.exe"), reverse=True):
        if c and Path(c).exists():
            return c
    raise SystemExit("Blender not found: pass --blender <path to blender.exe> or set BLENDER")


def run_blender(blender, script, *args):
    cmd = [blender, "-b", "--python", str(BLENDER_DIR / script), "--", *[str(a) for a in args]]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode != 0 or ("EXPORTED" not in done.stdout and "RENDERED" not in done.stdout):
        raise SystemExit(f"Blender failed ({' '.join(cmd)}):\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")


def export_joints(blender, fbx, step=1, first=None, last=None):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "joints.json"
        extra = [] if first is None else [first, last]
        run_blender(blender, "fbx_joints.py", fbx, out, step, *extra)
        return json.loads(out.read_text())


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def head_of(row, bone):
    return np.array(row[bone][0], float)


def flat(v):
    v = np.array(v, float)
    v[..., 2] = 0
    return unit(v)


def facing_direction(row, facing):
    """Horizontal unit vector from the performer towards the webcam, and the kicking side for "kick"."""
    if facing == "body":
        return unit(np.cross(UP, flat(head_of(row, "RightUpLeg") - head_of(row, "LeftUpLeg")))), None
    chest = unit(np.cross(UP, flat(head_of(row, "RightArm") - head_of(row, "LeftArm"))))
    if facing == "chest":
        return chest, None
    side = "Left" if head_of(row, "LeftFoot")[2] > head_of(row, "RightFoot")[2] else "Right"
    kick = flat(head_of(row, side + "Foot") - head_of(row, side + "UpLeg"))
    c = unit(np.cross(UP, kick))  # perpendicular to the kick, horizontal
    return (c if np.dot(c, chest) >= 0 else -c), side


def rotate_yaw(v, degrees):
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return r @ v


def landmarks(row, cam):
    """MediaPipe world landmarks (33 x 3: x image-right, y down, z away from the camera, metres, mid-hip origin)
    of the skeleton seen from direction `cam` (performer -> camera). Face points are estimated from the head bone."""
    P = {}
    for side in ("Left", "Right"):
        s = side.lower()
        P[f"{s}_shoulder"] = head_of(row, side + "Arm")
        P[f"{s}_elbow"] = head_of(row, side + "ForeArm")
        P[f"{s}_wrist"] = head_of(row, side + "Hand")
        hand = head_of(row, side + "HandMiddle1")
        for k in ("pinky", "index", "thumb"):
            P[f"{s}_{k}"] = hand
        P[f"{s}_hip"] = head_of(row, side + "UpLeg")
        P[f"{s}_knee"] = head_of(row, side + "Leg")
        ankle = head_of(row, side + "Foot")
        toe = head_of(row, side + "FootMiddle1")
        P[f"{s}_ankle"] = ankle
        P[f"{s}_foot_index"] = toe
        P[f"{s}_heel"] = ankle - unit(toe - ankle) * 0.06 - UP * 0.04
    # Face: head bone axis up the head, its forward chosen as the axis closest to the chest's forward.
    h0, h1 = np.array(row["Head"][0], float), np.array(row["Head"][1], float)
    up = unit(h1 - h0)
    chest = unit(np.cross(UP, flat(P["right_shoulder"] - P["left_shoulder"])))
    axes = [unit(a) for a in row["head_axes"]]
    fwd = max((s * a for a in axes for s in (1, -1)), key=lambda a: np.dot(a, chest))
    fwd = unit(fwd - np.dot(fwd, up) * up)
    right = unit(np.cross(fwd, up))
    c = h0 + up * 0.08
    P["nose"] = c + fwd * 0.10
    for side, sgn in (("left", -1), ("right", 1)):
        P[f"{side}_eye"] = c + up * 0.03 + fwd * 0.08 + right * 0.032 * sgn
        P[f"{side}_eye_inner"] = c + up * 0.03 + fwd * 0.085 + right * 0.018 * sgn
        P[f"{side}_eye_outer"] = c + up * 0.03 + fwd * 0.07 + right * 0.048 * sgn
        P[f"{side}_ear"] = c + right * 0.075 * sgn
    P["mouth_left"] = c - up * 0.045 + fwd * 0.09 - right * 0.022
    P["mouth_right"] = c - up * 0.045 + fwd * 0.09 + right * 0.022
    origin = (P["left_hip"] + P["right_hip"]) / 2
    look = -cam                       # camera viewing direction
    img_right = unit(np.cross(look, UP))
    world = np.zeros((len(MP_NAMES), 3))
    for i, name in enumerate(MP_NAMES):
        d = P[name] - origin
        world[i] = [np.dot(d, img_right), -np.dot(d, UP), np.dot(d, look)]
    return world, origin


def mirrored(world):
    """Left and right swapped (the same move with the other arm / leg), as seen from the same camera."""
    out = np.empty_like(world)
    for i, name in enumerate(MP_NAMES):
        twin = name.replace("left", "@").replace("right", "left").replace("@", "right")
        out[i] = world[IDX[twin]] * [-1, 1, 1]
    return out


# ---------------------------------------------------------------- scan

def angle(a, b, c):
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def runs(mask, score, min_len):
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(mask) and mask[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            yield i, j, i + int(np.argmax(score[i:j + 1]))
        i = j + 1


def scan(data):
    fr, fps = data["frames"], data["fps"]
    J = {k: np.array([r[k][0] for r in fr]) for k in fr[0] if k not in ("frame", "head_axes")}
    tail_head = np.array([r["Head"][1] for r in fr])
    floor = np.percentile(np.minimum(J["LeftFoot"][:, 2], J["RightFoot"][:, 2]), 5)
    hip = (J["LeftUpLeg"] + J["RightUpLeg"]) / 2
    fwd = np.cross(UP, flat(J["RightUpLeg"] - J["LeftUpLeg"]))
    ends = np.stack([J[k] for k in ("LeftHand", "RightHand", "LeftFoot", "RightFoot")], 1)
    speed = np.zeros(len(fr))
    speed[1:] = np.linalg.norm(np.diff(ends, axis=0), axis=-1).max(1) * fps
    torso = J["Neck"] - hip
    lean = np.degrees(np.arccos(np.clip(torso[:, 2] / np.linalg.norm(torso, axis=1), -1, 1)))
    found = []
    for side, other in (("Left", "Right"), ("Right", "Left")):
        w, e, s = J[side + "Hand"], J[side + "ForeArm"], J[side + "Arm"]
        straight = angle(s, e, w)
        arm = unit(w - s)
        dz = w[:, 2] - s[:, 2]
        punch = (straight > 160) & (np.sum(arm * fwd, 1) > 0.85) & (dz > -0.25) & (dz < 0.05) & (speed < 0.8)
        for i, j, k in runs(punch, straight - speed * 10, 3):
            found.append((k, "punch", side, "body", f"elbow {straight[k]:.0f} deg, hand {dz[k]:+.2f} m from shoulder"))
        fore = w - e
        block = (e[:, 2] > tail_head[:, 2] - 0.05) & (w[:, 2] > tail_head[:, 2] - 0.05) & (np.abs(fore[:, 2]) < 0.12) & (speed < 0.8)
        for i, j, k in runs(block, w[:, 2], 3):
            found.append((k, "face_block", side, "body", f"forearm {w[k, 2] - tail_head[k, 2]:+.2f} m above the head"))
        a, kn, t = J[side + "Foot"], J[side + "Leg"], J[side + "UpLeg"]
        legs = angle(t, kn, a)
        lift = a[:, 2] - floor
        high = (lift > (hip[:, 2] - floor) * 0.75) & (legs > 140)
        for i, j, k in runs(high, lift + legs / 400, 2):
            kind = "side_kick" if lean[k] > 55 else "front_kick"
            found.append((k, kind, side, "kick" if kind == "side_kick" else "body",
                          f"ankle {lift[k]:.2f} m, knee {legs[k]:.0f} deg, torso lean {lean[k]:.0f} deg"))
    for k, kind, side, facing, note in sorted(found):
        print(f"  {k / fps:6.1f} s  frame {fr[k]['frame']:5d}  {kind:10s} {side:5s}  (--facing {facing})  {note}")


# ---------------------------------------------------------------- make

def view(args, blender):
    """(joint row at --frame, performer->camera direction, mid-hip, kicking side) for --facing / --yaw."""
    row = export_joints(blender, args.fbx, 1, args.frame, args.frame)["frames"][0]
    cam, side = facing_direction(row, args.facing)
    if args.yaw:
        cam = rotate_yaw(cam, args.yaw)
    _, origin = landmarks(row, cam)
    return row, cam, origin, side


def camera_spot(cam, origin, distance):
    return origin + cam * distance + UP * 0.25, origin + UP * 0.15


def render_clip(args, blender, cam, origin, out):
    """The move around --frame as an MP4 seen from the template's view: a short still start, the move at --speed
    times the FBX's speed (1: every 2nd frame of 60 fps), a hold on the template pose, the return, and a short
    still end."""
    rate = 60  # the KCISA FBX frame rate
    f = args.frame
    start, end = f - int(round(args.before * rate)), f + int(round(args.after * rate))
    lead = int(round(args.lead * 30))
    step = 2.0 * args.speed  # FBX frames per 30 fps video frame
    into = [int(round(x)) for x in np.arange(start, f, step)]
    back = [int(round(x)) for x in np.arange(f + step, end + 1, step)]
    frames = [start] * lead + into + [f] * int(round(args.hold * 30)) + back + [end] * lead
    cam_pos, target = camera_spot(cam, origin, args.distance)
    with tempfile.TemporaryDirectory() as tmp:
        frames_file = Path(tmp) / "frames.json"
        frames_file.write_text(json.dumps(frames))
        run_blender(blender, "fbx_clip.py", args.fbx, frames_file, ",".join(f"{v:.4f}" for v in cam_pos),
                    ",".join(f"{v:.4f}" for v in target), out, 480, 640, 30, int(bool(args.mirror)))
    print(f"Saved {out} ({len(frames) / 30:.1f} s demonstration clip, looped by the Quest's booth guide)")


def clip(args):
    cfg = load_config(args.config)
    templates_dir = server_path(cfg["templates_dir"])
    blender = find_blender(args.blender)
    _, cam, origin, _ = view(args, blender)
    render_clip(args, blender, cam, origin, templates_dir / f"{args.target}.mp4")


def make(args):
    cfg = load_config(args.config)
    templates_dir = server_path(cfg["templates_dir"])
    blender = find_blender(args.blender)
    row, cam, origin, side = view(args, blender)
    world, origin = landmarks(row, cam)
    if args.mirror:
        world = mirrored(world)
    template = PoseTemplate(args.target, [{"world": world, "visibility": np.full(len(MP_NAMES), 0.99)}])

    path = templates_dir / f"{args.target}.json"
    if path.exists():
        old = PoseTemplate.load(path)
        sim = pose_similarity(old.people[0], world, np.full(len(MP_NAMES), 0.99))
        print(f"Similarity to the current {path.name}: {sim:.3f}")
        backup = templates_dir / "backup"
        backup.mkdir(exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for ext in (".json", ".jpg", ".mp4"):
            p = templates_dir / f"{args.target}{ext}"
            if p.exists():
                shutil.move(str(p), str(backup / f"{args.target}_{stamp}{ext}"))
    template.save(path)
    data_out = json.loads(path.read_text(encoding="utf-8"))
    data_out["source"] = {"fbx": Path(args.fbx).name, "frame": args.frame, "facing": args.facing, "yaw": args.yaw,
                          "mirror": args.mirror, "kick_side": side,
                          "credit": "2019 taekwondo poomsae 3D motion capture, KCISA (KOGL type 1)"}
    path.write_text(json.dumps(data_out, indent=1), encoding="utf-8")
    print(f"Saved {path} (frame {args.frame}, facing {args.facing}{', mirrored' if args.mirror else ''})")

    if not args.no_photo:
        cam_pos, target = camera_spot(cam, origin, args.distance)
        png = templates_dir / f"{args.target}.png"
        run_blender(blender, "fbx_render.py", args.fbx, args.frame, ",".join(f"{v:.4f}" for v in cam_pos),
                    ",".join(f"{v:.4f}" for v in target), png, 480, 640)
        import cv2
        img = cv2.imread(str(png))
        if args.mirror:
            img = cv2.flip(img, 1)
        cv2.imwrite(str(templates_dir / f"{args.target}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        png.unlink()
        print(f"Saved {templates_dir / (args.target + '.jpg')} (render of the instructor from the webcam's view)")
    if not args.no_clip:
        render_clip(args, blender, cam, origin, templates_dir / f"{args.target}.mp4")


def add_view_args(p):
    p.add_argument("fbx")
    p.add_argument("--frame", type=int, required=True, help="FBX frame number (scan prints them)")
    p.add_argument("--target", required=True, help="template name, e.g. punch, face_block, side_kick")
    p.add_argument("--facing", choices=("body", "chest", "kick"), default="body")
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--mirror", action="store_true", help="swap left and right")
    p.add_argument("--distance", type=float, default=3.4, help="camera distance of the renders (m)")
    p.add_argument("--before", type=float, default=1.0, help="clip: seconds of the move before the template frame")
    p.add_argument("--after", type=float, default=0.6, help="clip: seconds after it")
    p.add_argument("--hold", type=float, default=0.6, help="clip: seconds holding the template pose")
    p.add_argument("--lead", type=float, default=0.3, help="clip: still seconds at the start and the end")
    p.add_argument("--speed", type=float, default=1.0,
                   help="clip: playback speed of the move (the Quest's instructor ghost plays at 0.7)")
    p.add_argument("--config", default=str(PACKAGE_DIR / "config_taekwon4.json"))
    p.add_argument("--blender")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan", help="list punches, face blocks and kicks in an FBX")
    p_scan.add_argument("fbx")
    p_scan.add_argument("--blender")
    p_make = sub.add_parser("make", help="save one FBX frame as a booth template (+ photo and demonstration clip)")
    add_view_args(p_make)
    p_make.add_argument("--no-photo", action="store_true", help="skip the reference render")
    p_make.add_argument("--no-clip", action="store_true", help="skip the demonstration clip")
    p_clip = sub.add_parser("clip", help="only (re)render the demonstration clip <target>.mp4")
    add_view_args(p_clip)
    args = parser.parse_args(argv)
    if args.cmd == "scan":
        data = export_joints(find_blender(args.blender), args.fbx, 2)
        print(f"{Path(args.fbx).name}: {len(data['frames'])} frames at {data['fps']:g} fps")
        scan(data)
    elif args.cmd == "clip":
        clip(args)
    else:
        make(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
