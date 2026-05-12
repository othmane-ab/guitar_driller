import queue
import threading
import time
import numpy as np
import sounddevice as sd
import librosa

SAMPLE_RATE = 22050
BLOCK_SIZE = 4096
RMS_SILENCE      = 0.002   # below this → silence (clears require_silence)
RMS_NOTE_MIN     = 0.015   # below this → ignore (too quiet to be a real note)
VOICED_RATIO_MIN = 0.2
CONFIDENCE_MIN   = 0.1
DETECTION_GAP_S  = 0.3     # minimum seconds between consecutive detections
FMIN = librosa.note_to_hz('E2')
FMAX = librosa.note_to_hz('E6')

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def _freq_to_note(freq: float) -> tuple[str, float]:
    midi = 12 * np.log2(freq / 440.0) + 69
    midi_rounded = round(midi)
    name = NOTE_NAMES[midi_rounded % 12]
    octave = midi_rounded // 12 - 1
    cents = (midi - midi_rounded) * 100
    return f"{name}{octave}", cents


def _detect(audio: np.ndarray) -> tuple[str, float, float] | None:
    if np.sqrt(np.mean(audio ** 2)) < RMS_NOTE_MIN:
        return None

    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio, fmin=FMIN, fmax=FMAX, sr=SAMPLE_RATE
    )

    voiced = voiced_flag & ~np.isnan(f0)
    if voiced.sum() / len(voiced) < VOICED_RATIO_MIN:
        return None

    freq = float(np.median(f0[voiced]))
    confidence = float(np.mean(voiced_prob[voiced]))

    if confidence < CONFIDENCE_MIN:
        return None

    note, cents = _freq_to_note(freq)
    return note, cents, confidence


class _SDStream:
    """Thin wrapper so sd.InputStream matches the context-manager protocol."""
    def __init__(self, callback):
        self._s = sd.InputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                                  channels=1, callback=callback)
    def __enter__(self): self._s.start(); return self
    def __exit__(self, *_): self._s.stop(); self._s.close()


class NoteDetector:
    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._stream_cm = None
        self._lock = threading.Lock()
        self._require_silence = False
        self._last_detection_t = 0.0

    def start(self, stream_factory=None):
        """
        stream_factory: optional callable(callback) → context manager.
        Defaults to the real microphone via sd.InputStream.
        """
        if stream_factory is None:
            stream_factory = lambda cb: _SDStream(cb)

        def callback(indata, *_):
            audio = indata[:, 0].astype(np.float32)
            rms = float(np.sqrt(np.mean(audio ** 2)))

            with self._lock:
                if self._require_silence:
                    if rms < RMS_SILENCE:
                        self._require_silence = False
                    return
                now = time.monotonic()
                if now - self._last_detection_t < DETECTION_GAP_S:
                    return

            result = _detect(audio)  # outside lock — can be slow

            if result:
                with self._lock:
                    if not self._require_silence:   # re-check after detection
                        self._last_detection_t = time.monotonic()
                        self._queue.put((result[0], result[2], self._last_detection_t))

        self._stream_cm = stream_factory(callback)
        self._stream_cm.__enter__()

    def stop(self):
        if self._stream_cm:
            self._stream_cm.__exit__(None, None, None)
            self._stream_cm = None

    def get(self, timeout: float = 0.1) -> tuple[str, float, float] | None:
        """Returns (note, confidence, timestamp) or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self):
        with self._lock:
            self._require_silence = True
            self._last_detection_t = 0.0
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
