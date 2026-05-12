"""
Recording wrapper for drill sessions.

Intercepts the stream_factory callback to capture audio, then saves a WAV
to recordings/ on exit. Keeps the last MAX_KEEP files, oldest pruned first.

Usage:
    from recordings import recording_wrap
    rec = {}
    factory = recording_wrap(base_factory, label='chord_G+Am', sample_rate=22050, out=rec)
    # ... run drill with factory ...
    print(rec['path'])   # Path to saved WAV, or None if no audio captured
"""

import time
import wave
import numpy as np
from pathlib import Path

RECORDINGS_DIR = Path(__file__).parent / 'recordings'
MAX_KEEP = 10


def recording_wrap(stream_factory, label: str, sample_rate: int,
                   max_keep: int = MAX_KEEP, out: dict | None = None):
    """
    Return a new stream_factory that records audio and saves a WAV on exit.

    out: optional dict populated with {'path': Path | None} after the stream exits,
         so the caller can store the WAV filename alongside the session record.
    """

    def wrapped_factory(callback):
        chunks = []

        def tapping_callback(indata, *args):
            chunks.append(indata[:, 0].copy().astype(np.float32))
            callback(indata, *args)

        class _RecordingCM:
            def __enter__(self):
                self._inner = stream_factory(tapping_callback)
                self._inner.__enter__()
                return self

            def __exit__(self, *args):
                self._inner.__exit__(*args)
                path = _save(chunks, label, sample_rate, max_keep)
                if out is not None:
                    out['path'] = path

        return _RecordingCM()

    return wrapped_factory


def list_recordings() -> list[Path]:
    """Return recording files sorted oldest → newest."""
    if not RECORDINGS_DIR.exists():
        return []
    return sorted(RECORDINGS_DIR.glob('*.wav'))


def _save(chunks: list, label: str, sample_rate: int, max_keep: int) -> Path | None:
    if not chunks:
        return None
    RECORDINGS_DIR.mkdir(exist_ok=True)
    audio = np.concatenate(chunks)
    safe_label = label.replace('/', '-').replace(' ', '_')
    ts = time.strftime('%Y%m%d_%H%M%S')
    path = RECORDINGS_DIR / f"{ts}_{safe_label}.wav"
    _write_wav(path, audio, sample_rate)
    _prune(max_keep)
    print(f"  [rec] saved {path.name}  ({len(audio)/sample_rate:.1f}s)")
    return path


def _write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    with wave.open(str(path), 'w') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes(pcm.tobytes())


def _prune(max_keep: int) -> None:
    files = sorted(RECORDINGS_DIR.glob('*.wav'))
    for old in files[:-max_keep]:
        old.unlink()
