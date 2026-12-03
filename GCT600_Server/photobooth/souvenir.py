"""The souvenir: for each participant, the four shots as webcam photo + the avatar they chose, behind a QR code.

Turned on with config "souvenir": {"enabled": true, ...}; off by default.

Flow
  1. Unity on the wall PC (SouvenirRenderer) renders the team's avatar in every result it receives (A = MediaPipe
     preview, B = EgoExoMoCap refined) and POSTs the PNG here: POST /render?session=&shot=&slot=&variant=A|B.
     Saved as <output>/<session>/renders/shot<N>_<slot>_<variant>.png. Only from `render_from` addresses.
  2. Each participant picks A or B per shot with the Quest controller (QuestChoiceController); the Quest publishes
     its picks on relay channel "choice-<slot>" a few times a second: {"session", "slot", "picks": ["A", "B", ...],
     "done": bool}.
  3. When a slot's picks are done, the souvenir is composed into <output>/<session>/souvenir_<slot>/ (souvenir.png
     plus each photo and avatar), given a random link http://<public_host>:<port>/s/<token>, and the link with its
     QR code is published on relay channel "souvenir" for the wall display (SouvenirQrDisplay) and shown in the
     booth preview.

Privacy: the photos show faces and this PC has a public address. The web server answers only /s/<token> links
(128-bit random tokens, no listing) and drops them after `keep_hours`. Open only this port in the firewall,
never the pose ports (5000/5050/5055) or the relay.
"""

import base64
import html
import json
import logging
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .relay_link import POSE_HEADER, RETRY_SECONDS, connect, read_frame

LOG = logging.getLogger("photobooth.souvenir")
SAFE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VARIANTS = ("A", "B")
FONT_PATHS = ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf"]
DEFAULTS = {
    "enabled": False,
    "port": 5080,
    "public_host": "",          # empty: this PC's address on its default route
    "render_from": ["127.0.0.1"],  # who may POST avatar renders (the wall display PC)
    "keep_hours": 24,
    "choice_channels": {"A": "choice-A", "B": "choice-B"},
    "result_channel": "souvenir",
    "title": "태권네컷",
    "cell": [360, 450],         # width, height of each photo / avatar cell, pixels
}


# ---- relay ----

class JsonChannel:
    """Subscribes to a relay channel whose MAV1 packets carry JSON; calls on_message(dict) on its own thread."""

    def __init__(self, host, port, channel, on_message):
        self.host, self.port, self.channel, self.on_message = host, port, channel, on_message
        self._stop = threading.Event()
        self._sock = None
        self.status = "Starting"
        self._thread = threading.Thread(target=self._run, name=f"json-{channel}", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def _run(self):
        while not self._stop.is_set():
            try:
                self._sock = connect(self.host, self.port, self.channel, "subscriber")
                self.status = "Connected"
                while not self._stop.is_set():
                    packet = read_frame(self._sock)
                    try:
                        message = json.loads(packet[POSE_HEADER.size:].decode("utf-8"))
                    except ValueError as exc:
                        LOG.warning("'%s': bad message (%s)", self.channel, exc)
                        continue
                    try:
                        self.on_message(message)
                    except Exception:
                        LOG.exception("'%s': handler failed", self.channel)
            except (OSError, ValueError, ConnectionError) as exc:
                if self._stop.is_set():
                    break
                self.status = f"Retrying ({exc})"
            finally:
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
            self._stop.wait(RETRY_SECONDS)


# ---- composing ----

def render_path(session_dir, shot, slot, variant):
    return Path(session_dir) / "renders" / f"shot{int(shot) + 1}_{slot}_{variant}.png"


def _person_slot(shot_dir, label_slots):
    """The Quest slot of the person in a one-person shot folder: from its MediaPipe result (slot "A"/"B" when the
    camera matched a Quest), else its label through label_slots (P0 -> A)."""
    result = Path(shot_dir) / "result_preview_placeholder.json"
    if result.exists():
        people = json.loads(result.read_text(encoding="utf-8")).get("people") or []
        if len(people) == 1 and people[0].get("slot") in VARIANTS:
            return people[0]["slot"]
    info = json.loads((Path(shot_dir) / "shot.json").read_text(encoding="utf-8"))
    labels = info.get("labels") or []
    if len(labels) == 1:
        return label_slots.get(labels[0], labels[0])
    return None


def render_keys(shot_dir, slot):
    """Names a render of this shot's person may carry: Unity names it by the result's person slot, which is the
    Quest slot when the camera matched a Quest and the position label (P0/P1) otherwise."""
    keys = [slot]
    if shot_dir is not None:
        info = json.loads((Path(shot_dir) / "shot.json").read_text(encoding="utf-8"))
        keys += [label for label in info.get("labels") or [] if label not in keys]
    return keys


def shot_folders(session_dir, slot, label_slots):
    """shot index -> this participant's shot folder."""
    out = {}
    for d in sorted(Path(session_dir).glob("shot_*")):
        if not (d / "shot.json").exists():
            continue
        info = json.loads((d / "shot.json").read_text(encoding="utf-8"))
        if _person_slot(d, label_slots) == slot:
            out[int(info["shot"])] = d
    return out


def person_photo(shot_dir, margin=0.25):
    """The shot photo cropped around its person (BGR), or the whole photo."""
    from .ghost import photo_crop
    from .shot import DetectedPerson
    image = cv2.imread(str(Path(shot_dir) / "image.png"))
    if image is None:
        return None
    info = json.loads((Path(shot_dir) / "shot.json").read_text(encoding="utf-8"))
    people = [DetectedPerson(np.asarray(p["image"]), np.asarray(p["world"]), np.asarray(p["visibility"]))
              for p in info.get("people") or []]
    return photo_crop(image, people, margin) if people else image


def _fit(image, w, h, background=(245, 245, 245)):
    """image (BGR or BGRA) scaled to fit w x h, centred on a plain background."""
    cell = np.full((h, w, 3), background, np.uint8)
    if image is None or not image.size:
        return cell
    ih, iw = image.shape[:2]
    s = min(w / iw, h / ih)
    small = cv2.resize(image, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    if small.shape[2] == 4:  # alpha from the avatar render
        alpha = small[:, :, 3:4].astype(np.float32) / 255.0
        region = cell[y:y + small.shape[0], x:x + small.shape[1]].astype(np.float32)
        cell[y:y + small.shape[0], x:x + small.shape[1]] = (small[:, :, :3] * alpha + region * (1 - alpha)).astype(np.uint8)
    else:
        cell[y:y + small.shape[0], x:x + small.shape[1]] = small
    return cell


def _text(image, text, xy, size, color=(30, 30, 30), anchor="la"):
    """Draws (Korean) text with Pillow; plain OpenCV text when no font is found."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        font_path = next((p for p in FONT_PATHS if Path(p).exists()), None)
        if font_path is None:
            raise OSError("no font")
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text(xy, text, font=ImageFont.truetype(font_path, size), fill=color[::-1], anchor=anchor)
        image[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except (ImportError, OSError):
        cv2.putText(image, text.encode("ascii", "replace").decode(), (int(xy[0]), int(xy[1]) + size),
                    cv2.FONT_HERSHEY_SIMPLEX, size / 30, color, 2)


def compose(session_dir, slot, picks, label_slots, out_dir, title="", cell=(360, 450), total=None):
    """Writes souvenir.png (photo | chosen avatar, one row per shot) and the single images into out_dir.
    Returns (list of file names written, notes about missing pieces)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folders = shot_folders(session_dir, slot, label_slots)
    rows = total or max([len(picks)] + [i + 1 for i in folders])
    w, h = cell
    pad, head = 16, 90
    sheet = np.full((head + rows * (h + pad) + pad, 2 * w + 3 * pad, 3), 255, np.uint8)
    files, notes = ["souvenir.png"], []
    for n in range(rows):
        pick = picks[n] if n < len(picks) and picks[n] in VARIANTS else None
        photo = person_photo(folders[n]) if n in folders else None
        if photo is None:
            notes.append(f"shot {n + 1}: no photo")
        avatar = None
        keys = render_keys(folders.get(n), slot)
        for variant in ([pick] if pick else []) + [v for v in VARIANTS if v != pick]:
            path = next((p for p in (render_path(session_dir, n, k, variant) for k in keys) if p.exists()), None)
            if path is not None:
                avatar = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if variant != pick:
                    notes.append(f"shot {n + 1}: {pick or 'no pick'} render missing, used {variant}")
                break
        else:
            notes.append(f"shot {n + 1}: no avatar render")
        y = head + pad + n * (h + pad)
        sheet[y:y + h, pad:pad + w] = _fit(photo, w, h)
        sheet[y:y + h, 2 * pad + w:2 * pad + 2 * w] = _fit(avatar, w, h)
        if photo is not None:
            cv2.imwrite(str(out_dir / f"photo_{n + 1}.jpg"), photo, [cv2.IMWRITE_JPEG_QUALITY, 92])
            files.append(f"photo_{n + 1}.jpg")
        if avatar is not None:
            cv2.imwrite(str(out_dir / f"avatar_{n + 1}.png"), avatar)
            files.append(f"avatar_{n + 1}.png")
    if title:
        _text(sheet, title, (sheet.shape[1] // 2, head // 2 + 8), 48, anchor="mm")
    cv2.imwrite(str(out_dir / "souvenir.png"), sheet)
    return files, notes


def qr_png(text, scale=8, border=4):
    """A QR code of `text` as PNG bytes (OpenCV's encoder, no extra package)."""
    code = cv2.QRCodeEncoder.create().encode(text)
    code = cv2.resize(code, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    code = cv2.copyMakeBorder(code, border * scale, border * scale, border * scale, border * scale,
                              cv2.BORDER_CONSTANT, value=255)
    ok, png = cv2.imencode(".png", code)
    return png.tobytes()


def default_host():
    """This PC's address on its default route (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


# ---- web ----

class Links:
    """token -> (folder, files, expiry); kept in <output>/souvenir_links.json so links survive a restart."""

    def __init__(self, path, keep_hours):
        self.path, self.keep = Path(path), keep_hours * 3600.0
        self._lock = threading.Lock()
        self._links = {}
        if self.path.exists():
            try:
                self._links = json.loads(self.path.read_text(encoding="utf-8"))
            except ValueError:
                self._links = {}

    def add(self, folder, files):
        token = secrets.token_urlsafe(16)
        with self._lock:
            self._links[token] = {"folder": str(folder), "files": list(files), "expires": time.time() + self.keep}
            self._save()
        return token

    def get(self, token):
        with self._lock:
            link = self._links.get(token)
            if link is not None and link["expires"] < time.time():
                del self._links[token]
                self._save()
                return None
            return link

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._links), encoding="utf-8")


class SouvenirServer:
    def __init__(self, output_dir, links, port, render_from):
        self.output_dir, self.links, self.render_from = Path(output_dir), links, set(render_from)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "booth"

            def log_message(self, fmt, *args):
                LOG.debug("%s " + fmt, self.client_address[0], *args)

            def _send(self, code, body=b"", kind="text/plain; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Robots-Tag", "noindex")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parts = [p for p in urlparse(self.path).path.split("/") if p]
                if len(parts) not in (2, 3) or parts[0] != "s":
                    return self._send(404, b"not found")
                link = outer.links.get(parts[1])
                if link is None:
                    return self._send(404, b"not found or expired")
                if len(parts) == 2:
                    return self._send(200, outer.page(parts[1], link).encode("utf-8"), "text/html; charset=utf-8")
                name = parts[2]
                if name not in link["files"]:
                    return self._send(404, b"not found")
                data = (Path(link["folder"]) / name).read_bytes()
                kind = "image/png" if name.endswith(".png") else "image/jpeg"
                return self._send(200, data, kind)

            def do_POST(self):
                if self.client_address[0] not in outer.render_from:
                    return self._send(403, b"forbidden")
                url = urlparse(self.path)
                if url.path != "/render":
                    return self._send(404, b"not found")
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    session, slot, variant, shot = q["session"], q["slot"], q["variant"], int(q["shot"])
                except (KeyError, ValueError):
                    return self._send(400, b"session, shot, slot, variant needed")
                if not (SAFE.match(session) and SAFE.match(slot) and variant in VARIANTS and 0 <= shot < 100):
                    return self._send(400, b"bad parameters")
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= 16 * 1024 * 1024:
                    return self._send(400, b"bad size")
                data = self.rfile.read(size)
                if not data.startswith(b"\x89PNG"):
                    return self._send(400, b"PNG expected")
                path = render_path(outer.output_dir / session, shot, slot, variant)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                LOG.info("Avatar render %s", path.relative_to(outer.output_dir))
                return self._send(200, b"ok")

        self.httpd = ThreadingHTTPServer(("0.0.0.0", int(port)), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, name="souvenir-web", daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    @staticmethod
    def page(token, link):
        images = "".join(f'<p><a href="/s/{token}/{html.escape(f)}" download><img src="/s/{token}/{html.escape(f)}" '
                         f'alt="{html.escape(f)}"></a></p>' for f in link["files"])
        return ("<!doctype html><html lang=ko><head><meta charset=utf-8><meta name=viewport "
                "content='width=device-width,initial-scale=1'><meta name=robots content=noindex>"
                "<title>태권네컷</title><style>body{font-family:sans-serif;margin:16px;background:#fafafa}"
                "img{max-width:100%;border-radius:8px}</style></head><body><h1>태권네컷</h1>"
                "<p>사진을 길게 눌러 저장하세요. 이 링크는 하루 뒤 사라집니다.</p>" + images + "</body></html>")


class SouvenirService:
    """Choice listeners + composer + web server (see the module docstring)."""

    def __init__(self, settings, output_dir, relay, label_slots, publisher_factory=None):
        self.settings = dict(DEFAULTS, **(settings or {}))
        self.output_dir = Path(output_dir)
        self.label_slots = label_slots
        self.links = Links(self.output_dir / "souvenir_links.json", float(self.settings["keep_hours"]))
        self.server = SouvenirServer(self.output_dir, self.links, self.settings["port"], self.settings["render_from"])
        self.host = self.settings["public_host"] or default_host()
        self.session = None
        self.total = None
        self.done = {}      # slot -> picks already composed for this session
        self.latest = {}    # slot -> {"url", "qr_png"} for the booth preview
        self._lock = threading.Lock()
        self.publisher = None
        if publisher_factory is not None:
            self.publisher = publisher_factory(self.settings["result_channel"])
        self.channels = [JsonChannel(relay["host"], relay["port"], ch, self.on_choice).start()
                         for ch in self.settings["choice_channels"].values()]
        # The relay hands a subscriber only its newest message, so the links are repeated (two souvenirs finishing
        # together must both reach the wall display).
        self._stop = threading.Event()
        threading.Thread(target=self._repeat, name="souvenir-repeat", daemon=True).start()
        LOG.info("Souvenir links on http://%s:%d/s/<token> (open only this port in the firewall)", self.host,
                 self.server.port)

    def new_session(self, session, total):
        with self._lock:
            self.session, self.total = session, total
            self.done, self.latest = {}, {}
        if self.publisher is not None:  # clears the old QR codes on the wall
            self.publisher.send({"session": session, "slot": "", "url": "", "qr_png": ""})

    def _message(self, session, slot, item):
        return {"session": session, "slot": slot, "url": item["url"],
                "qr_png": base64.b64encode(item["qr_png"]).decode("ascii")}

    def _repeat(self, every=2.0):
        while not self._stop.wait(every):
            with self._lock:
                messages = [self._message(self.session, slot, item) for slot, item in sorted(self.latest.items())]
            if self.publisher is not None:
                for m in messages:
                    self.publisher.send(m)

    def on_choice(self, message):
        slot, picks = message.get("slot"), list(message.get("picks") or [])
        if not message.get("done") or slot not in VARIANTS:
            return
        with self._lock:
            if message.get("session") != self.session or self.done.get(slot) == picks:
                return  # an old session, or the same picks repeated
            self.done[slot] = picks
            session = self.session
        self.make(session, slot, picks)

    def make(self, session, slot, picks):
        session_dir = self.output_dir / session
        out = session_dir / f"souvenir_{slot}"
        files, notes = compose(session_dir, slot, picks, self.label_slots, out, self.settings["title"],
                               tuple(self.settings["cell"]), self.total)
        for note in notes:
            LOG.warning("Souvenir %s %s: %s", session, slot, note)
        token = self.links.add(out, files)
        url = f"http://{self.host}:{self.server.port}/s/{token}"
        qr = qr_png(url)
        (out / "qr.png").write_bytes(qr)
        with self._lock:
            self.latest[slot] = {"url": url, "qr_png": qr}
        if self.publisher is not None:
            self.publisher.send(self._message(session, slot, self.latest[slot]))
        LOG.info("Souvenir for %s ready: %s (picks %s)", slot, url, picks)
        return url

    def close(self):
        self._stop.set()
        for ch in self.channels:
            ch.stop()
        self.server.close()
