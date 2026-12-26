"""Finds where the farmer starts and stops talking in raw phone sound (8 kHz, 16-bit, one channel)."""

import io
import wave
from collections import deque
from typing import Optional

import numpy as np

RATE = 8000
FRAME_MS = 20
FRAME_BYTES = RATE * 2 * FRAME_MS // 1000
QUIET_LEVEL = 250  # a phone line's own hiss is below this
START_MS, BEFORE_MS, MAX_MS = 100, 300, 25_000  # the transcriber takes under 30 s
END_MS = 3000        # people stop to think in the middle of a question
END_YES_NO_MS = 2000  # after a yes or no question there is little to think about


class Ear:
    def __init__(self) -> None:
        self._rest = b""
        self._noise = QUIET_LEVEL / 3
        self.end_ms = END_MS
        self.reset()

    def reset(self) -> None:
        self._before: deque = deque(maxlen=(BEFORE_MS + START_MS) // FRAME_MS)
        self._speech = bytearray()
        self._loud = self._silent = 0

    @property
    def hearing(self) -> bool:
        return bool(self._speech)

    def feed(self, pcm: bytes) -> Optional[bytes]:
        """Give it sound as it arrives. Returns the whole utterance once the farmer stops."""
        self._rest += pcm
        while len(self._rest) >= FRAME_BYTES:
            frame, self._rest = self._rest[:FRAME_BYTES], self._rest[FRAME_BYTES:]
            done = self._frame(frame)
            if done:
                return done
        return None

    def _frame(self, frame: bytes) -> Optional[bytes]:
        level = float(np.sqrt(np.mean(np.frombuffer(frame, "<i2").astype(np.float64) ** 2)))
        loud = level > max(QUIET_LEVEL, self._noise * 3)
        if not self._speech:
            self._before.append(frame)
            if loud:
                self._loud += FRAME_MS
            else:
                self._loud = 0
            # Follows a fan or tractor within a second or two; falls fast, rises slowly.
            self._noise += (level - self._noise) * (0.02 if level > self._noise else 0.2)
            if self._loud >= START_MS:
                self._speech += b"".join(self._before)
                self._silent = 0
            return None
        self._speech += frame
        self._loud = self._loud + FRAME_MS if loud else 0
        # A click or a crackle is not speech: it must not start the whole wait again.
        self._silent = 0 if self._loud >= START_MS else self._silent + FRAME_MS
        if self._silent >= self.end_ms or len(self._speech) >= MAX_MS * RATE * 2 // 1000:
            # The silence at the end is cut off: the transcriber charges for every second.
            extra = max(0, self._silent - BEFORE_MS) // FRAME_MS * FRAME_BYTES
            done = bytes(self._speech[:len(self._speech) - extra])
            self.reset()
            return done
        return None


def as_wav(pcm: bytes) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm)
    return out.getvalue()
