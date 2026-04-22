import os
import tempfile
import threading
import queue
import numpy as np
import sounddevice as sd
import soundfile as sf
import autochord

SAMPLE_RATE = 44100
BUFFER_SECONDS = 2
BLOCK_SIZE = 4096
RMS_THRESHOLD = 0.001

_audio_buffer = []
_buffer_lock = threading.Lock()
_result_queue: queue.Queue = queue.Queue()


def _format_chord(label: str) -> str:
    """Convert 'A:maj' → 'A', 'A:min' → 'Am', 'N' → ''"""
    if label == 'N':
        return ''
    root, quality = label.split(':')
    return root if quality == 'maj' else f"{root}m"


def _run_inference(audio: np.ndarray):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
        tmp_path = f.name
    try:
        sf.write(tmp_path, audio, SAMPLE_RATE)
        labels = autochord.recognize(tmp_path)
        # pick most frequent non-N chord
        counts: dict[str, int] = {}
        for _, _, chord in labels:
            if chord != 'N':
                counts[chord] = counts.get(chord, 0) + 1
        if counts:
            best = max(counts, key=counts.__getitem__)
            confidence = counts[best] / sum(counts.values())
            _result_queue.put((_format_chord(best), confidence))
    finally:
        os.unlink(tmp_path)


def callback(indata, *_):
    audio = indata[:, 0].astype(np.float32)
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < RMS_THRESHOLD:
        return

    with _buffer_lock:
        _audio_buffer.append(audio.copy())
        total = sum(len(b) for b in _audio_buffer)
        if total >= SAMPLE_RATE * BUFFER_SECONDS:
            full = np.concatenate(_audio_buffer)
            _audio_buffer.clear()
            threading.Thread(target=_run_inference, args=(full,), daemon=True).start()


print("Guitar Chord Detector (autochord)")
print("==================================")
print("Strum a chord and hold it. Press Ctrl+C to stop.\n")

with sd.InputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=callback):
    try:
        while True:
            try:
                chord, confidence = _result_queue.get(timeout=0.2)
                if chord:
                    print(f"  {chord:<4}  conf: {confidence:.0%}")
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        print("\nStopped.")
