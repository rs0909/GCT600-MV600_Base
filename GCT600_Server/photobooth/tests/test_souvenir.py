"""Souvenir: composing, QR, the token web server, and choices arriving over the relay.

    cd GCT600_Server
    python -m unittest photobooth.tests.test_souvenir
"""

import json
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from photobooth.relay_link import ResultPublisher
from photobooth.souvenir import (Links, SouvenirServer, SouvenirService, compose, qr_png, render_path,
                                 shot_folders)
from photobooth.tests.fakes import arms_up, person, t_pose


def make_shot(session_dir, n, label, slot=None):
    d = Path(session_dir) / f"shot_{n + 1}_{label}"
    d.mkdir(parents=True)
    image = np.full((480, 640, 3), 120, np.uint8)
    cv2.imwrite(str(d / "image.png"), image)
    p = person(arms_up() if n % 2 else t_pose())
    (d / "shot.json").write_text(json.dumps({"shot": n, "labels": [label], "people": [p.to_dict()]}),
                                 encoding="utf-8")
    if slot is not None:
        (d / "result_preview_placeholder.json").write_text(json.dumps({"people": [{"slot": slot}]}),
                                                           encoding="utf-8")
    return d


def make_render(session_dir, n, slot, variant, color):
    path = render_path(session_dir, n, slot, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.zeros((300, 200, 4), np.uint8)
    rgba[50:250, 50:150] = (*color, 255)
    cv2.imwrite(str(path), rgba)


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(url, data):
    req = urllib.request.Request(url, data=data, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


class ComposeTests(unittest.TestCase):
    def test_folders_by_slot_and_label(self):
        with tempfile.TemporaryDirectory() as d:
            make_shot(d, 0, "P0", "A")
            make_shot(d, 0, "P1", "B")
            make_shot(d, 1, "P1")  # no Quest matched: label P1 -> B
            self.assertEqual(sorted(shot_folders(d, "A", {"P0": "A", "P1": "B"})), [0])
            self.assertEqual(sorted(shot_folders(d, "B", {"P0": "A", "P1": "B"})), [0, 1])

    def test_sheet_uses_the_picked_avatar_and_reports_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            for n in range(2):
                make_shot(d, n, "P0", "A")
            make_render(d, 0, "A", "A", (0, 0, 255))
            make_render(d, 0, "A", "B", (255, 0, 0))
            make_render(d, 1, "A", "A", (0, 255, 0))
            out = Path(d) / "souvenir_A"
            files, notes = compose(d, "A", ["B", "B"], {}, out, "태권네컷", (180, 225), total=3)
            sheet = cv2.imread(str(out / "souvenir.png"))
            self.assertEqual(sheet.shape[1], 2 * 180 + 3 * 16)
            self.assertEqual(sheet.shape[0], 90 + 3 * (225 + 16) + 16)
            avatar1 = cv2.imread(str(out / "avatar_1.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual(tuple(avatar1[150, 100, :3]), (255, 0, 0))  # B was picked for shot 1
            self.assertIn("photo_1.jpg", files)
            self.assertTrue(any("shot 2" in n and "used A" in n for n in notes))
            self.assertTrue(any("shot 3" in n and "no photo" in n for n in notes))

    def test_renders_named_by_position_label_are_found(self):
        with tempfile.TemporaryDirectory() as d:
            make_shot(d, 0, "P1")  # no Quest matched: Unity names the render P1
            make_render(d, 0, "P1", "B", (255, 0, 0))
            files, notes = compose(d, "B", ["B"], {"P1": "B"}, Path(d) / "out", total=1)
            self.assertIn("avatar_1.png", files)
            self.assertEqual(notes, [])


class QrTests(unittest.TestCase):
    def test_round_trip(self):
        url = "http://192.0.2.10:5080/s/abc_DEF-123"
        image = cv2.imdecode(np.frombuffer(qr_png(url), np.uint8), cv2.IMREAD_GRAYSCALE)
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(image)
        self.assertEqual(text, url)


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.links = Links(self.dir / "links.json", keep_hours=1)
        self.server = SouvenirServer(self.dir, self.links, 0, ["127.0.0.1"])
        self.base = f"http://127.0.0.1:{self.server.port}"

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def test_render_upload_rules(self):
        png = cv2.imencode(".png", np.zeros((4, 4, 3), np.uint8))[1].tobytes()
        self.assertEqual(post(self.base + "/render?session=s1&shot=0&slot=A&variant=B", png), 200)
        self.assertTrue(render_path(self.dir / "s1", 0, "A", "B").exists())
        self.assertEqual(post(self.base + "/render?session=../x&shot=0&slot=A&variant=B", png), 400)
        self.assertEqual(post(self.base + "/render?session=s1&shot=0&slot=A&variant=C", png), 400)
        self.assertEqual(post(self.base + "/render?session=s1&shot=0&slot=A&variant=A", b"not a png"), 400)
        self.server.render_from = {"10.0.0.9"}
        self.assertEqual(post(self.base + "/render?session=s1&shot=0&slot=A&variant=A", png), 403)

    def test_links_serve_only_their_files_until_they_expire(self):
        folder = self.dir / "s1" / "souvenir_A"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "souvenir.png"), np.zeros((4, 4, 3), np.uint8))
        (folder / "secret.txt").write_text("x")
        token = self.links.add(folder, ["souvenir.png"])
        self.assertGreaterEqual(len(token), 20)
        code, body = get(f"{self.base}/s/{token}")
        self.assertEqual(code, 200)
        self.assertIn(b"souvenir.png", body)
        self.assertEqual(get(f"{self.base}/s/{token}/souvenir.png")[0], 200)
        self.assertEqual(get(f"{self.base}/s/{token}/secret.txt")[0], 404)
        self.assertEqual(get(f"{self.base}/s/wrongtoken")[0], 404)
        self.assertEqual(get(f"{self.base}/")[0], 404)
        self.assertEqual(get(f"{self.base}/s1/souvenir_A/souvenir.png")[0], 404)
        self.links._links[token]["expires"] = time.time() - 1
        self.assertEqual(get(f"{self.base}/s/{token}")[0], 404)
        # Links survive a restart.
        token2 = self.links.add(folder, ["souvenir.png"])
        self.assertIsNotNone(Links(self.dir / "links.json", 1).get(token2))


class ServiceOverRelayTests(unittest.TestCase):
    def test_quest_picks_make_a_souvenir_and_publish_its_link(self):
        from photobooth.tests.test_integration import Collector, RelayFixture
        relay = RelayFixture()
        collector = Collector(relay.port, "souvenir")
        collector.start()
        with tempfile.TemporaryDirectory() as d:
            session_dir = Path(d) / "sess1"
            for n in range(2):
                make_shot(session_dir, n, "P0", "A")
                make_render(session_dir, n, "A", "A", (0, 0, 255))
                make_render(session_dir, n, "A", "B", (255, 0, 0))
            service = SouvenirService({"port": 0, "public_host": "192.0.2.10"}, d,
                                      {"host": "127.0.0.1", "port": relay.port}, {"P0": "A"},
                                      lambda ch: ResultPublisher("127.0.0.1", relay.port, ch).start())
            quest = ResultPublisher("127.0.0.1", relay.port, "choice-A").start()
            try:
                service.new_session("sess1", 2)
                time.sleep(0.5)
                quest.send({"session": "sess1", "slot": "A", "picks": ["B", ""], "done": False})
                quest.send({"session": "old", "slot": "A", "picks": ["B", "A"], "done": True})
                for _ in range(3):  # the Quest repeats its state
                    quest.send({"session": "sess1", "slot": "A", "picks": ["B", "A"], "done": True})
                deadline = time.time() + 5
                while not collector.messages and time.time() < deadline:
                    time.sleep(0.05)
                time.sleep(0.3)
                links = [m for m in collector.messages if m["slot"]]
                self.assertEqual({m["url"] for m in links}.__len__(), 1)  # one souvenir (repeated for the wall)
                message = links[0]
                self.assertEqual((message["session"], message["slot"]), ("sess1", "A"))
                self.assertTrue(message["url"].startswith(f"http://192.0.2.10:{service.server.port}/s/"))
                self.assertTrue((session_dir / "souvenir_A" / "souvenir.png").exists())
                local = message["url"].replace("192.0.2.10", "127.0.0.1")
                self.assertEqual(get(local)[0], 200)
                self.assertIn("A", service.latest)
            finally:
                quest.stop()
                service.close()
                collector.sock.close()
                relay.close()


if __name__ == "__main__":
    unittest.main()
