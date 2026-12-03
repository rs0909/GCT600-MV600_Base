"""avatar_relay.py clients: head channel subscribers with a time-stamped history, and a result publisher.

Same framing and MAV1 header as avatar_relay.py / MetaAvatarNetworkProtocol.cs.
Each connection runs on its own daemon thread and reconnects until stopped.
"""

import bisect
import json
import logging
import math
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

POSE_HEADER = struct.Struct("<4sId7f")  # magic, sequence, sender time, px py pz qx qy qz qw
MAX_PACKET = 1024 * 1024
RETRY_SECONDS = 2.0
LOG = logging.getLogger("photobooth.relay")


def write_frame(sock, payload):
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def read_exactly(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise ConnectionError("Relay closed the connection")
        data.extend(chunk)
    return bytes(data)


def read_frame(sock, maximum=MAX_PACKET):
    size = struct.unpack("!I", read_exactly(sock, 4))[0]
    if not 0 < size <= maximum:
        raise ValueError(f"Invalid frame size: {size}")
    return read_exactly(sock, size)


def connect(host, port, channel, role):
    sock = socket.create_connection((host, port), timeout=5)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    write_frame(sock, json.dumps({"version": 1, "role": role, "channel": channel}).encode("utf-8"))
    ack = json.loads(read_frame(sock, 1024))
    if not ack.get("ok"):
        sock.close()
        raise ConnectionError(f"Relay rejected {role} '{channel}': {ack.get('error', ack)}")
    sock.settimeout(None)
    return sock


def encode_packet(sequence, timestamp, payload, root=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)):
    if not payload:
        raise ValueError("MAV1 packets need a non-empty payload")
    packet = POSE_HEADER.pack(b"MAV1", sequence & 0xFFFFFFFF, timestamp, *root) + payload
    if len(packet) > MAX_PACKET:
        raise ValueError(f"Packet too large: {len(packet)} bytes")
    return packet


def decode_header(packet):
    if len(packet) <= POSE_HEADER.size:
        raise ValueError("Packet shorter than the MAV1 header")
    magic, sequence, sender_time, *pose = POSE_HEADER.unpack_from(packet)
    if magic != b"MAV1" or not all(math.isfinite(v) for v in [sender_time, *pose]):
        raise ValueError("Invalid MAV1 header")
    return sequence, sender_time, pose


@dataclass
class HeadSample:
    pc_time: float        # time.time() when the packet arrived on this PC
    quest_time: float     # sender clock (Quest Time.realtimeSinceStartupAsDouble)
    sequence: int
    position: tuple       # x, y, z in the senders' reference space
    rotation: tuple       # x, y, z, w

    def to_dict(self, offset):
        return {
            "pc_time": self.pc_time,
            "quest_time": self.quest_time,
            # Quest clock mapped onto the PC clock (see HeadChannel.clock_offset).
            "quest_time_on_pc": self.quest_time + offset if offset is not None else None,
            "sequence": self.sequence,
            "position": list(self.position),
            "rotation": list(self.rotation),
        }


class HeadChannel:
    """Subscribes to one head channel and keeps the last `history_seconds` of samples."""

    def __init__(self, host, port, channel, history_seconds=10.0):
        self.host, self.port, self.channel = host, port, channel
        self.history_seconds = history_seconds
        self._samples = deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = None
        self._offset = None
        self._offset_session = None
        self.status = "Starting"
        self._thread = threading.Thread(target=self._run, name=f"head-{channel}", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    @property
    def clock_offset(self):
        """Estimated pc_time - quest_time. The smallest difference seen is the one with the least network delay."""
        with self._lock:
            return self._offset

    def latest(self, max_age=0.5):
        with self._lock:
            if not self._samples or time.time() - self._samples[-1].pc_time > max_age:
                return None
            return self._samples[-1]

    def window(self, start, end):
        """Samples whose arrival time is in [start, end], plus the estimated clock offset."""
        with self._lock:
            times = [s.pc_time for s in self._samples]
            lo, hi = bisect.bisect_left(times, start), bisect.bisect_right(times, end)
            return list(self._samples)[lo:hi], self._offset

    def _add(self, sample):
        with self._lock:
            # A smaller sequence means the Quest app restarted: its clock restarted too.
            if self._samples and sample.sequence < self._samples[-1].sequence:
                self._samples.clear()
                self._offset = None
            offset = sample.pc_time - sample.quest_time
            self._offset = offset if self._offset is None else min(self._offset, offset)
            self._samples.append(sample)
            cutoff = sample.pc_time - self.history_seconds
            while self._samples and self._samples[0].pc_time < cutoff:
                self._samples.popleft()

    def _run(self):
        reported = None
        while not self._stop.is_set():
            try:
                self._sock = connect(self.host, self.port, self.channel, "subscriber")
                self.status = "Connected"
                LOG.info("Subscribed to '%s' on %s:%s", self.channel, self.host, self.port)
                reported = None
                while not self._stop.is_set():
                    packet = read_frame(self._sock)
                    try:
                        sequence, quest_time, pose = decode_header(packet)
                    except ValueError as exc:
                        LOG.warning("'%s': %s", self.channel, exc)
                        continue
                    self._add(HeadSample(time.time(), quest_time, sequence, tuple(pose[:3]), tuple(pose[3:])))
            except (OSError, ValueError, ConnectionError) as exc:
                if self._stop.is_set():
                    break
                self.status = f"Retrying ({exc})"
                if reported != str(exc):
                    LOG.warning("Head channel '%s': %s. Retrying every %.0f s.", self.channel, exc, RETRY_SECONDS)
                    reported = str(exc)
            finally:
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
            self._stop.wait(RETRY_SECONDS)
        self.status = "Stopped"


class ResultPublisher:
    """Publishes JSON results on one channel. send() never blocks; the newest unsent results are kept."""

    def __init__(self, host, port, channel, backlog=16):
        self.host, self.port, self.channel = host, port, channel
        self._queue = deque(maxlen=backlog)
        self._cond = threading.Condition()
        self._stop = False
        self._sequence = 0
        self.status = "Starting"
        self._thread = threading.Thread(target=self._run, name=f"publish-{channel}", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def send(self, result):
        payload = json.dumps(result, separators=(",", ":")).encode("utf-8")
        with self._cond:
            packet = encode_packet(self._sequence, time.time(), payload)
            self._sequence += 1
            self._queue.append(packet)
            self._cond.notify_all()

    def _run(self):
        reported = None
        while True:
            with self._cond:
                if self._stop:
                    break
            try:
                sock = connect(self.host, self.port, self.channel, "publisher")
            except (OSError, ValueError, ConnectionError) as exc:
                self.status = f"Retrying ({exc})"
                if reported != str(exc):
                    LOG.warning("Publisher '%s': %s. Retrying every %.0f s.", self.channel, exc, RETRY_SECONDS)
                    reported = str(exc)
                with self._cond:
                    self._cond.wait(RETRY_SECONDS)
                continue
            self.status = "Connected"
            LOG.info("Publishing on '%s' at %s:%s", self.channel, self.host, self.port)
            reported = None
            try:
                with sock:
                    while True:
                        with self._cond:
                            while not self._queue and not self._stop:
                                self._cond.wait()
                            if self._stop:
                                return
                            packet = self._queue[0]
                        write_frame(sock, packet)
                        with self._cond:
                            if self._queue and self._queue[0] is packet:
                                self._queue.popleft()
            except OSError as exc:
                self.status = f"Retrying ({exc})"
                LOG.warning("Publisher '%s' lost the relay: %s", self.channel, exc)
        self.status = "Stopped"
