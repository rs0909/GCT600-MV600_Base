"""Each headset's session step, so the booth shoots a visitor only while their headset shows a shot.

The Quest session UI (Unity Assets/Poomsae SessionFlow, linked by Assets/Scripts/QuestVR/BoothSessionLink) runs
each visitor's session: welcome -> choose avatar -> enter the dojang -> practice -> the shots -> pick your shots ->
take off the headset. BoothSessionLink publishes where it is on relay channel "step-<slot>" a few times a second:

    {"version": 1, "slot": "A", "step": "Shots", "shot": 0, "visitor": "A-638512..."}

steps: Welcome, ChooseAvatar, EnterDojang, Practice, Shots, Review, TakeOff, Done. shot: the shot index (0-3) at
"Shots". visitor: changes when the headset starts a new visitor's session (at Welcome).

With independent sessions the booth then (Booth.gate):
  - matches and shoots that slot's person only at "Shots", for the headset's shot (forward only);
  - after config "shot_timeout" seconds without a shot, takes their best-scoring frame (the headset waits for it);
  - starts that slot over for a new visitor, and a new booth session (recording, souvenir) when the other slot is
    idle too.
The headset learns of each shot from the booth status (slots[].shot) and fires its flash and shutter sound then.
A slot without fresh messages (no session UI, or the headset is off) is shot as before, whenever it matches.
"""

import logging
import threading
import time

from .souvenir import JsonChannel

LOG = logging.getLogger("photobooth.headset_steps")
DEFAULTS = {"enabled": True, "channels": {"A": "step-A", "B": "step-B"}, "stale_seconds": 3.0}
ACTIVE_STEPS = {"ChooseAvatar", "EnterDojang", "Practice", "Shots", "Review"}


class HeadsetSteps:
    def __init__(self, host, port, channels, stale_seconds=3.0):
        self.stale_seconds = float(stale_seconds)
        self._lock = threading.Lock()
        self._latest = {}    # slot -> (monotonic time, message)
        self._visitor = {}   # slot -> last visitor id seen
        self._step = {}      # slot -> last step logged
        self._channels = [JsonChannel(host, port, channel, lambda m, s=slot: self._on(s, m)).start()
                          for slot, channel in channels.items()]
        self.slots = list(channels)

    def _on(self, slot, message):
        if not isinstance(message, dict):
            return
        with self._lock:
            self._latest[slot] = (time.monotonic(), message)

    def current(self, slot):
        """The slot's newest message, or None when there is none from the last `stale_seconds`."""
        with self._lock:
            entry = self._latest.get(slot)
        if entry is None or time.monotonic() - entry[0] > self.stale_seconds:
            return None
        return entry[1]

    def idle(self, slot):
        m = self.current(slot)
        return m is None or m.get("step") not in ACTIVE_STEPS

    def apply(self, booth):
        """Gate the booth's people by their headsets' steps. Returns the slots where a new visitor started."""
        started = []
        for slot in self.slots:
            m = self.current(slot)
            if m is None:
                booth.ungate(slot)
                continue
            step = m.get("step")
            if step != self._step.get(slot):
                self._step[slot] = step
                LOG.info("Headset %s: %s%s", slot, step, f" {int(m.get('shot', 0)) + 1}" if step == "Shots" else "")
            visitor = m.get("visitor")
            if visitor and visitor != self._visitor.get(slot):
                known = slot in self._visitor
                self._visitor[slot] = visitor
                if known:  # not on the booth's start: a visitor already in session keeps their shots
                    booth.reset_person(slot)
                    started.append(slot)
            shooting = step == "Shots"
            booth.gate(slot, shooting, m.get("shot") if shooting else None)
        return started

    def close(self):
        for channel in self._channels:
            channel.stop()
