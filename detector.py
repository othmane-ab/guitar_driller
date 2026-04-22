import queue
import time
import numpy as np
import sounddevice as sd
import librosa

SAMPLE_RATE = 22050
BLOCK_SIZE = 4096
RMS_THRESHOLD = 0.001
VOICED_RATIO_MIN = 0.2
CONFIDENCE_MIN = 0.05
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
    if np.sqrt(np.mean(audio ** 2)) < RMS_THRESHOLD:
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


class NoteDetector:
    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._stream = None
        self._require_silence = False

    def start(self):
        def callback(indata, *_):
            audio = indata[:, 0].astype(np.float32)
            rms = float(np.sqrt(np.mean(audio ** 2)))
            if self._require_silence:
                if rms < RMS_THRESHOLD:
                    self._require_silence = False
                return
            result = _detect(audio)
            if result:
                self._queue.put((result[0], result[2], time.monotonic()))

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            channels=1,
            callback=callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()

    def get(self, timeout: float = 0.1) -> tuple[str, float, float] | None:
        """Returns (note, confidence, timestamp) or None on timeout."""
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def flush(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._require_silence = True
