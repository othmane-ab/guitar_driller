"""
SyntheticStream — drop-in replacement for sd.InputStream in tests.

Feeds a scripted chord sequence into the drill callback at real time
(or faster with speed > 1.0).

sequence: [(chord_name, duration_s), ...]
Use ('', duration_s) for silence gaps between chords.
"""

import threading
import time
import numpy as np
import sounddevice as sd

from drills.chord_change_drill import SAMPLE_RATE, BLOCK_SIZE
from tests.audio_source import get_chord_audio


class SyntheticStream:

    def __init__(self, callback, sequence: list[tuple],
                 sample_rate: int = SAMPLE_RATE,
                 block_size: int = BLOCK_SIZE,
                 speed: float = 1.0,
                 audible: bool = False):
        self._callback = callback
        self._sample_rate = sample_rate
        self._block_size = block_size
        self._speed = speed
        self._audible = audible
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        # Pre-build audio before the drill timer starts
        segments = []
        for chord_name, dur in sequence:
            if chord_name == '':
                segments.append(np.zeros(int(sample_rate * dur), dtype=np.float32))
            else:
                segments.append(get_chord_audio(chord_name, dur, sample_rate))
        self._full = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)

    def __enter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        sleep_per_block = self._block_size / self._sample_rate / self._speed
        if self._audible:
            sd.play(self._full, samplerate=self._sample_rate)
        pos = 0
        while pos < len(self._full) and not self._stop.is_set():
            chunk = self._full[pos: pos + self._block_size]
            if len(chunk) < self._block_size:
                chunk = np.pad(chunk, (0, self._block_size - len(chunk)))
            self._callback(chunk.reshape(-1, 1), None, None, None)
            pos += self._block_size
            time.sleep(sleep_per_block)
        if self._audible:
            sd.stop()
