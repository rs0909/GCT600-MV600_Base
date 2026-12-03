"""A second pose port for Unity clients beyond the wall display (e.g. the Quest's first-person Mixamo body).

server_pose.py's 5050 socket serves one client at a time, and the wall display holds it. This port sends the
same pose-0 payload (one JSON line per frame, the format StreamClient reads) to any number of clients.
It keeps its own depth smoothing so the wall display's is not advanced twice per frame.
When nobody is in view the last pose is repeated, so a silent connection means a lost connection.

With `pick` (per-slot ports, config "pose_slot_ports"), the port sends one chosen person instead of pose 0:
pick() returns that person's index in the current result, or None (not in view: the last pose is repeated).
The photo booth picks the person wearing that Quest slot, so each headset gets its own body and the other's.
"""
import json
import logging
import socket
import threading
import time

LOG = logging.getLogger("photobooth.pose_fanout")


class PoseFanout:
    def __init__(self, server_pose, port, rate=30.0, pick=None, smoothing=None):
        from depth_module import DepthState, build_pose_payload  # On sys.path once server_pose is imported.
        self.sp = server_pose
        self.port = int(port)
        self.period = 1.0 / float(rate)
        self.depth = DepthState(server_pose.depth_state.cfg)
        self.build = build_pose_payload
        self.pick = pick
        # One Euro filter on the streamed landmarks (config "pose_smoothing"); None or enabled false: raw.
        smoothing = smoothing or {}
        self.smoother = None
        if smoothing.get("enabled"):
            from .smoothing import LandmarkSmoother
            self.smoother = LandmarkSmoother(**{k: smoothing[k] for k in ("min_cutoff", "beta", "d_cutoff", "max_gap")
                                                if k in smoothing})
        self.clients = []
        self.clients_lock = threading.Lock()
        threading.Thread(target=self._accept, name=f"pose-fanout-{self.port}", daemon=True).start()
        threading.Thread(target=self._broadcast, name="pose-fanout-send", daemon=True).start()

    def _accept(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            server.bind(("0.0.0.0", self.port))
        except OSError as exc:
            LOG.error("Pose fan-out port %d unavailable: %s", self.port, exc)
            return
        server.listen(8)
        LOG.info("Pose fan-out listening on %d", self.port)
        while True:
            conn, addr = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(1.0)  # A client that stops reading is dropped instead of stalling the others.
            with self.clients_lock:
                self.clients.append((conn, addr))
                count = len(self.clients)
            LOG.info("Pose client %s:%d connected (%d on port %d)", addr[0], addr[1], count, self.port)

    def _broadcast(self):
        last_result = None
        line = None
        while True:
            time.sleep(self.period)
            sp = self.sp
            with sp.lock:
                result = sp.current_landmarks_result
                if result is not None and result is not last_result and result.pose_landmarks:
                    index = 0 if self.pick is None else self.pick()
                    if index is not None and 0 <= index < len(result.pose_landmarks):
                        # The face detector finds one face, assumed to be pose 0's (as server_pose does).
                        face = sp.current_face_result if index == 0 else None
                        payload = self.build(result, self.depth, pose_index=index, face_result=face)
                        if payload is not None:
                            if self.smoother is not None:
                                self.smoother(payload, time.time(), key=index)
                            line = (json.dumps(payload) + "\n").encode("utf-8")
                last_result = result
            if line is None:
                continue
            with self.clients_lock:
                clients = list(self.clients)
            dead = []
            for conn, addr in clients:
                try:
                    conn.sendall(line)
                except OSError:
                    dead.append((conn, addr))
            if dead:
                with self.clients_lock:
                    for item in dead:
                        if item in self.clients:
                            self.clients.remove(item)
                        try:
                            item[0].close()
                        except OSError:
                            pass
                        LOG.info("Pose client %s:%d disconnected", item[1][0], item[1][1])
