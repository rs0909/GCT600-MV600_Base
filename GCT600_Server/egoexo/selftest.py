"""Check a running egoexo.server with made-up Quest head data (no camera, no booth needed).

    python -m egoexo.selftest [--url http://127.0.0.1:5070]

Sends a person standing still facing reference +z (eyes 1.65 m high), then one crouching to 1.1 m, and checks
that the returned body stands on the floor under the head. Runs in either conda env (standard library + numpy).
"""

import argparse
import json
import math
import sys
import time
import urllib.request

import numpy as np


def head_samples(eye_height, t0=1000.0, seconds=4.0, rate=72.0, x=0.0, z=2.0):
    samples = []
    for i in range(int(seconds * rate)):
        t = t0 - seconds + 0.5 + i / rate
        sway = 0.01 * math.sin(2 * math.pi * 0.5 * t)
        samples.append({"pc_time": t, "quest_time_on_pc": t, "position": [x + sway, eye_height, z],
                        "rotation": [0.0, 0.0, 0.0, 1.0]})
    return samples


def post(url, request):
    data = json.dumps(request).encode("utf-8")
    req = urllib.request.Request(url.rstrip("/") + "/infer", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as answer:
        return json.loads(answer.read().decode("utf-8"))


def check(name, answer, eye_height):
    if not answer.get("ok"):
        print(f"[{name}] FAILED: {answer.get('error')}")
        return False
    joints = dict(zip(answer["names"], np.asarray(answer["positions"]).reshape(-1, 3)))
    feet = min(joints["left_foot"][1], joints["right_foot"][1], joints["left_ankle"][1], joints["right_ankle"][1])
    head, pelvis = joints["head"][1], joints["pelvis"][1]
    eyes = (joints["left_eye"] + joints["right_eye"]) / 2
    print(f"[{name}] {answer['mode']} in {answer['seconds']} s: eyes y {eyes[1]:.2f} (Quest {eye_height:.2f}), "
          f"head {head:.2f}, pelvis {pelvis:.2f}, lowest foot {feet:.2f}; "
          f"eyes at x {eyes[0]:+.2f} z {eyes[2]:.2f} (Quest 0, 2)")
    for w in answer.get("warnings", []):
        print("   warning:", w)
    return abs(eyes[1] - eye_height) < 0.12 and np.hypot(eyes[0], eyes[2] - 2.0) < 0.15


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:5070")
    args = parser.parse_args(argv)
    ok = True
    for name, eye_height in (("standing", 1.65), ("crouching", 1.10)):
        request = {"shot_time": 1000.0, "after": 0.3, "quest": head_samples(eye_height), "floor_y": 0.0,
                   "camera": None, "frames": []}
        started = time.time()
        answer = post(args.url, request)
        ok &= check(name, answer, eye_height)
        print(f"   round trip {time.time() - started:.2f} s")
        if name == "standing" and answer.get("ok"):
            joints = dict(zip(answer["names"], np.asarray(answer["positions"]).reshape(-1, 3)))
            feet = min(joints["left_foot"][1], joints["right_foot"][1])
            ok &= feet < 0.2 and joints["pelvis"][1] > 0.75
    print("OK" if ok else "CHECK THE NUMBERS ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
