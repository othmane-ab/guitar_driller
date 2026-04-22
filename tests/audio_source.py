"""
Resolves audio for a chord or note:
  1. Real recording in tests/samples/  (most realistic)
  2. Karplus-Strong synthesis          (always available)

Chord samples:  tests/samples/G.wav, Am.wav, Cadd9.wav …
Note samples:   tests/samples/note_G3.wav, note_A2.wav …
"""

from pathlib import Path
import numpy as np
import librosa

from drills.chord_change_drill import SAMPLE_RATE
from tests.synth import chord_audio, note_audio

SAMPLES_DIR = Path(__file__).parent / 'samples'


def get_chord_audio(chord_name: str, duration: float = 2.0,
                    sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    path = SAMPLES_DIR / f"{chord_name}.wav"
    if path.exists():
        audio, _ = librosa.load(str(path), sr=sample_rate, duration=duration, mono=True)
        return audio.astype(np.float32)
    return chord_audio(chord_name, duration, sample_rate)


def get_note_audio(note_name: str, duration: float = 1.5,
                   sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    path = SAMPLES_DIR / f"note_{note_name}.wav"
    if path.exists():
        audio, _ = librosa.load(str(path), sr=sample_rate, duration=duration, mono=True)
        return audio.astype(np.float32)
    return note_audio(note_name, duration, sample_rate)


def source_label(chord_name: str) -> str:
    """Returns 'recorded' or 'synth' — useful for test output."""
    return 'recorded' if (SAMPLES_DIR / f"{chord_name}.wav").exists() else 'synth'
