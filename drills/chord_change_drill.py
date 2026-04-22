import queue
import time
import threading
import numpy as np
import sounddevice as sd
import librosa

SAMPLE_RATE = 22050
BLOCK_SIZE = 2048
WINDOW_SECONDS = 0.8
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_SECONDS)
RMS_THRESHOLD = 0.001
CONFIDENCE_THRESHOLD = 0.75

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
NOTE_INDEX = {n: i for i, n in enumerate(NOTE_NAMES)}
NOTE_INDEX.update({'Db': 1, 'Eb': 3, 'Gb': 6, 'Ab': 8, 'Bb': 10})

CHORD_INTERVALS = {
    '':     [0, 4, 7],
    'm':    [0, 3, 7],
    '7':    [0, 4, 7, 10],
    'maj7': [0, 4, 7, 11],
    'm7':   [0, 3, 7, 10],
    'sus2': [0, 2, 7],
    'sus4': [0, 5, 7],
    '5':    [0, 7],
    'dim':  [0, 3, 6],
    'aug':  [0, 4, 8],
    'add9': [0, 2, 4, 7],
}

CPM_WEAK   = 30
CPM_STRONG = 50


def _build_template(root, intervals):
    t = np.zeros(12)
    for i in intervals:
        t[(root + i) % 12] = 1.0
    return t / np.linalg.norm(t)


ALL_TEMPLATES = {
    (NOTE_NAMES[r] if q == '' else f"{NOTE_NAMES[r]}{q}"): _build_template(r, iv)
    for r in range(12)
    for q, iv in CHORD_INTERVALS.items()
}


def parse_chord(name: str) -> str:
    for note in sorted(NOTE_INDEX, key=len, reverse=True):
        if name.startswith(note):
            quality = name[len(note):]
            if quality in CHORD_INTERVALS:
                root = NOTE_INDEX[note]
                return NOTE_NAMES[root] if quality == '' else f"{NOTE_NAMES[root]}{quality}"
    raise ValueError(f"Unknown chord: '{name}'")


def detect_chord(audio: np.ndarray, templates: dict) -> tuple[str | None, float]:
    """Detect chord from a raw audio buffer. Returns (chord_name, confidence)."""
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < RMS_THRESHOLD:
        return None, 0.0
    chroma = librosa.feature.chroma_cqt(y=audio, sr=SAMPLE_RATE)
    vec = chroma.mean(axis=1)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return None, 0.0
    vec /= norm
    best, best_score = None, -1.0
    for name, tmpl in templates.items():
        score = float(np.dot(vec, tmpl))
        if score > best_score:
            best, best_score = name, score
    return best, best_score


def pair_key(a: str, b: str) -> str:
    """Canonical sorted key for an unordered pair."""
    return '-'.join(sorted([a, b]))


class ChordChangeDrill:
    """
    Runs a timed chord change drill between a set of chords.
    Returns a result dict: {changes, cpm, avg_conf, duration_s}
    """

    def __init__(self, chords: list[str], duration_s: int = 60):
        self.chords = [parse_chord(c) for c in chords]
        self.duration_s = duration_s
        self._templates = {c: ALL_TEMPLATES[c] for c in self.chords}

        self._buf = np.zeros(WINDOW_SIZE, dtype=np.float32)
        self._queue: queue.Queue = queue.Queue()

        self.changes = 0
        self.confidences: list[float] = []
        self._last_chord: str | None = None
        self._running = False

    def _callback(self, indata, *_):
        self._queue.put(indata[:, 0].astype(np.float32).copy())

    def _detect(self) -> tuple[str | None, float]:
        return detect_chord(self._buf, self._templates)

    def run(self, on_change=None, on_tick=None, stream_factory=None) -> dict:
        """
        Run the drill for duration_s seconds.
        on_change(chord, conf, changes, elapsed) — called on each valid change
        on_tick(elapsed, remaining) — called each audio block
        stream_factory: optional callable(callback) → context manager, for testing
        """
        if stream_factory is None:
            stream_factory = lambda cb: sd.InputStream(
                samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=cb
            )

        self.changes = 0
        self.confidences = []
        self._last_chord = None
        self._running = True
        self._queue = queue.Queue()

        with stream_factory(self._callback):
            start = time.monotonic()
            deadline = start + self.duration_s
            while time.monotonic() < deadline:
                # Drain ALL queued chunks so the buffer stays current
                got_chunk = False
                while True:
                    try:
                        chunk = self._queue.get_nowait()
                        self._buf = np.roll(self._buf, -len(chunk))
                        self._buf[-len(chunk):] = chunk
                        got_chunk = True
                    except queue.Empty:
                        break

                if not got_chunk:
                    time.sleep(0.01)
                    continue

                chord, conf = self._detect()
                elapsed = time.monotonic() - start

                if on_tick:
                    on_tick(elapsed, deadline - time.monotonic())

                if chord and conf >= CONFIDENCE_THRESHOLD:
                    if chord != self._last_chord and self._last_chord is not None:
                        self.changes += 1
                        self.confidences.append(conf)
                        if on_change:
                            on_change(chord, conf, self.changes, elapsed)
                    self._last_chord = chord
                # silence: keep _last_chord so next detection registers as a change

        self._running = False
        elapsed_s = time.monotonic() - start
        cpm = round(self.changes / (elapsed_s / 60))
        avg_conf = float(np.mean(self.confidences)) if self.confidences else 0.0
        return {
            'changes': self.changes,
            'cpm': cpm,
            'avg_conf': avg_conf,
            'duration_s': round(elapsed_s),
        }
