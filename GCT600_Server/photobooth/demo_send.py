"""Send a synthetic four-shot session to the relay, to check the Unity display without a camera or Quest.

    cd GCT600_Server
    python avatar_relay.py                 # in another terminal
    python -m photobooth.demo_send         # then press Play in Unity with a PhotoBoothDisplay
"""

import argparse
import logging
import time

import numpy as np

from .camera import CameraModel
from .refiners import RESULT_VERSION, PlaceholderRefiner
from .relay_link import ResultPublisher
from .shot import DetectedPerson, Shot
from .skeleton import IDX, MP_NAMES

# MediaPipe world axes: x right (image), y down, z away from the camera; hip-centred, metres.
BASE = {
    "nose": (0, -0.60, -0.08), "left_eye": (0.03, -0.63, -0.06), "right_eye": (-0.03, -0.63, -0.06),
    "left_ear": (0.07, -0.61, 0), "right_ear": (-0.07, -0.61, 0),
    "left_shoulder": (0.18, -0.45, 0), "right_shoulder": (-0.18, -0.45, 0),
    "left_elbow": (0.20, -0.18, 0), "right_elbow": (-0.20, -0.18, 0),
    "left_wrist": (0.22, 0.08, 0), "right_wrist": (-0.22, 0.08, 0),
    "left_hip": (0.10, 0, 0), "right_hip": (-0.10, 0, 0),
    "left_knee": (0.10, 0.45, 0), "right_knee": (-0.10, 0.45, 0),
    "left_ankle": (0.10, 0.90, 0), "right_ankle": (-0.10, 0.90, 0),
    "left_foot_index": (0.10, 0.95, -0.12), "right_foot_index": (-0.10, 0.95, -0.12),
}
POSES = {
    "standing": {},
    "arms up": {"left_elbow": (0.22, -0.72, 0), "left_wrist": (0.25, -0.98, 0),
                "right_elbow": (-0.22, -0.72, 0), "right_wrist": (-0.25, -0.98, 0)},
    "T pose": {"left_elbow": (0.45, -0.45, 0), "left_wrist": (0.70, -0.45, 0),
               "right_elbow": (-0.45, -0.45, 0), "right_wrist": (-0.70, -0.45, 0)},
    "V and kick": {"left_elbow": (0.38, -0.68, 0), "left_wrist": (0.55, -0.90, 0),
                   "right_elbow": (-0.38, -0.68, 0), "right_wrist": (-0.55, -0.90, 0),
                   "right_knee": (-0.15, 0.20, -0.40), "right_ankle": (-0.15, 0.55, -0.55)},
}


def synthetic_person(overrides, center_px, size=(640, 480), px_per_m=200.0):
    world = np.zeros((len(MP_NAMES), 3))
    for name, p in {**BASE, **overrides}.items():
        world[IDX[name]] = p
    image = np.zeros_like(world)
    image[:, 0] = (center_px[0] + world[:, 0] * px_per_m) / size[0]
    image[:, 1] = (center_px[1] + world[:, 1] * px_per_m) / size[1]
    return DetectedPerson(image, world, np.ones(len(world)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5060)
    parser.add_argument("--channel", default="photo")
    parser.add_argument("--people", type=int, choices=(1, 2), default=2)
    parser.add_argument("--interval", type=float, default=1.5, help="seconds between shots")
    parser.add_argument("--together", action="store_true",
                        help="one shot of both people (rules all/any) instead of one shot per person (rule each)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    publisher = ResultPublisher(args.host, args.port, args.channel).start()
    deadline = time.time() + 5
    while publisher.status != "Connected" and time.time() < deadline:
        time.sleep(0.1)
    if publisher.status != "Connected":
        print(f"Relay not reachable at {args.host}:{args.port} ({publisher.status}). Is avatar_relay.py running?")
        return 1

    session = time.strftime("demo_%H%M%S")
    publisher.send({"version": RESULT_VERSION, "session": session, "shot": -1, "total": len(POSES),
                    "stage": "session", "refiner": "", "target": "", "frame_time": time.time(), "people": []})
    cam = CameraModel.from_fov(640, 480, 60)
    refiner = PlaceholderRefiner(default_depth=2.5)
    centers = [(320, 260)] if args.people == 1 else [(230, 260), (410, 260)]
    for index, (name, overrides) in enumerate(POSES.items()):
        time.sleep(args.interval)
        people = [synthetic_person(overrides, c) for c in centers]
        ids = [f"P{i}" for i in range(len(people))] if len(people) > 1 else ["P0"]
        frame = np.zeros((480, 640, 3), np.uint8)
        if args.together:
            groups = [(people, ids)]
        else:  # rule "each": the people are shot one after the other, into the same photo
            groups = [([p], [pid]) for p, pid in zip(people, ids)]
        for k, (group, labels) in enumerate(groups):
            if k:
                time.sleep(0.6)
            shot = Shot(session, index, len(POSES), name, 1.0, frame, time.time(), group, camera=cam, labels=labels)
            publisher.send(refiner.refine(shot))
            print(f"Sent shot {index + 1}/{len(POSES)}: {name} ({', '.join(labels)})")
    time.sleep(0.5)
    publisher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
