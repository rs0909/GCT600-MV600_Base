"""End to end: avatar_relay.py + a fake Quest head + a fake EgoExoMoCap server + the booth on a synthetic video,
one manual shot.

    cd GCT600_Server
    python -m unittest photobooth.tests.test_integration
"""

import http.server
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from egoexo import convert
from photobooth import app
from photobooth.relay_link import HeadChannel, ResultPublisher, connect, encode_packet, read_frame, write_frame

SERVER_DIR = Path(__file__).resolve().parents[2]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class FakeEgoExoServer:
    """Answers /infer like egoexo/server.py (a body standing at the Quest head) and keeps the requests."""

    def __init__(self):
        self.requests = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                outer.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                head = np.asarray(outer.requests[-1]["quest"][-1]["position"])
                body = json.dumps({"ok": True, "mode": "ego", "names": convert.OUTPUT_NAMES,
                                   "positions": np.tile(head, (len(convert.OUTPUT_NAMES), 1)).ravel().tolist(),
                                   "bones": convert.OUTPUT_BONES, "frame": 86, "exo_frames": 0, "seconds": 0.01,
                                   "warnings": []}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class RelayFixture:
    def __init__(self):
        self.port = free_port()
        self.proc = subprocess.Popen([sys.executable, str(SERVER_DIR / "avatar_relay.py"), "--host", "127.0.0.1",
                                      "--port", str(self.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                socket.create_connection(("127.0.0.1", self.port), timeout=0.2).close()
                return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("avatar_relay.py did not start")

    def close(self):
        self.proc.terminate()
        self.proc.wait(5)


class FakeQuest(threading.Thread):
    """Publishes 45-byte head packets like HeadPoseSender, with its own clock starting at 0."""

    def __init__(self, port, channel, position):
        super().__init__(daemon=True)
        self.port, self.channel, self.position = port, channel, position
        self.stop = threading.Event()

    def run(self):
        sock = connect("127.0.0.1", self.port, self.channel, "publisher")
        start, seq = time.monotonic(), 0
        with sock:
            while not self.stop.is_set():
                write_frame(sock, encode_packet(seq, time.monotonic() - start, b"H", (*self.position, 0, 0, 0, 1)))
                seq += 1
                time.sleep(1 / 30)


class Collector(threading.Thread):
    def __init__(self, port, channel):
        super().__init__(daemon=True)
        self.sock = connect("127.0.0.1", port, channel, "subscriber")
        self.messages = []

    def run(self):
        try:
            while True:
                self.messages.append(json.loads(read_frame(self.sock)[44:]))
        except OSError:
            pass


class RelayLinkTests(unittest.TestCase):
    def setUp(self):
        self.relay = RelayFixture()

    def tearDown(self):
        self.relay.close()

    def test_head_history_clock_offset_and_result_round_trip(self):
        quest = FakeQuest(self.relay.port, "head-A", (0.1, 1.6, 1.5))
        head = HeadChannel("127.0.0.1", self.relay.port, "head-A").start()
        quest.start()
        collector = Collector(self.relay.port, "photo")
        collector.start()
        publisher = ResultPublisher("127.0.0.1", self.relay.port, "photo").start()
        try:
            time.sleep(1.0)
            sample = head.latest()
            self.assertIsNotNone(sample)
            np.testing.assert_allclose(sample.position, (0.1, 1.6, 1.5), atol=1e-6)
            samples, offset = head.window(time.time() - 0.5, time.time())
            self.assertGreater(len(samples), 5)
            # Quest time mapped onto the PC clock lands within a frame or two of the arrival time.
            for s in samples:
                self.assertLess(abs(s.quest_time + offset - s.pc_time), 0.1)
            publisher.send({"hello": 1})
            deadline = time.time() + 3
            while not collector.messages and time.time() < deadline:
                time.sleep(0.05)
            self.assertEqual(collector.messages, [{"hello": 1}])
        finally:
            quest.stop.set()
            head.stop()
            publisher.stop()
            collector.sock.close()


class BoothEndToEndTests(unittest.TestCase):
    def test_manual_shot_saves_bundle_and_publishes(self):
        relay = RelayFixture()
        quest = FakeQuest(relay.port, "head-A", (0.0, 1.6, 2.0))
        quest.start()
        collector = Collector(relay.port, "photo")
        collector.start()
        status = Collector(relay.port, "booth")
        status.start()
        egoexo = FakeEgoExoServer()
        try:
            with tempfile.TemporaryDirectory() as d:
                d = Path(d)
                video = d / "blank.avi"
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
                for i in range(60):
                    writer.write(np.full((480, 640, 3), 90 + i, np.uint8))
                writer.release()
                config = d / "config.json"
                config.write_text(json.dumps({
                    "templates_dir": str(d / "templates"), "output_dir": str(d / "out"),
                    "camera_file": str(d / "camera.json"),
                    "relay": {"port": relay.port}, "quest_window": {"before": 1.0, "after": 0.3},
                    "refiners": ["placeholder", "egoexomocap"],
                    "egoexomocap": {"url": egoexo.url, "timeout": 5.0},
                }))
                time.sleep(1.0)  # let some head history build up
                # Real time between frames so the Quest window covers the shot.
                original = cv2.VideoCapture.read

                def slow_read(cap):
                    time.sleep(1 / 30)
                    return original(cap)

                cv2.VideoCapture.read = slow_read
                try:
                    code = app.main(["--config", str(config), "--camera", str(video), "--no-window", "--no-unity",
                                     "--shoot-at", "20"])
                finally:
                    cv2.VideoCapture.read = original
                self.assertEqual(code, 0)

                shots = list((d / "out").glob("*/shot_1"))
                self.assertEqual(len(shots), 1)
                shot = shots[0]
                self.assertTrue((shot / "image.png").exists())
                info = json.loads((shot / "shot.json").read_text())
                self.assertEqual(info["target"], "manual:pose1")
                self.assertGreater(len(info["quest"]["A"]["samples"]), 10)
                self.assertEqual(info["quest"]["B"]["samples"], [])
                self.assertTrue(info["camera"]["source"].startswith("default"))
                self.assertTrue((shot / "result_preview_placeholder.json").exists())
                # EgoExoMoCap: the Quest A head window went to the server; its body came back as the refined result.
                self.assertEqual(len(egoexo.requests), 1)
                request = egoexo.requests[0]
                self.assertGreater(len(request["quest"]), 10)
                self.assertEqual(request["frames"], [])  # no calibrated camera pose: no frames sent
                refined = json.loads((shot / "result_refined_egoexomocap.json").read_text())
                self.assertEqual(refined["people"][0]["anchor"], "egoexomocap-ego")
                self.assertEqual(refined["people"][0]["names"], convert.OUTPUT_NAMES)

            deadline = time.time() + 3
            while len(collector.messages) < 3 and time.time() < deadline:
                time.sleep(0.05)
            stages = [(m["stage"], m["shot"]) for m in collector.messages]
            self.assertEqual(stages[:2], [("session", -1), ("preview", 0)])
            self.assertIn(("refined", 0), stages)

            # Live status for Unity's PhotoBoothGuide: no template yet, then the cooldown after the shot.
            seen = [(m["state"], m["target"]) for m in status.messages]
            self.assertIn(("no-template", "pose1"), seen)
            self.assertIn(("cooldown", "pose2"), seen)  # the manual shot moved on to the next target
            self.assertLess(seen.index(("no-template", "pose1")), seen.index(("cooldown", "pose2")))
            self.assertTrue(all(m["template"] == [] for m in status.messages))
        finally:
            egoexo.close()
            quest.stop.set()
            collector.sock.close()
            status.sock.close()
            relay.close()


if __name__ == "__main__":
    unittest.main()
