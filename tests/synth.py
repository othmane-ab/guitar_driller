"""
Karplus-Strong plucked string synthesis.

Produces guitar-like tones for testing without real hardware.
All output is float32 at SAMPLE_RATE.
"""

import numpy as np
from drills.chord_change_drill import NOTE_INDEX, CHORD_INTERVALS, parse_chord, SAMPLE_RATE

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

MIDI_LOW  = 40   # E2 ~82 Hz  (low E string open)
MIDI_HIGH = 76   # E5 ~659 Hz (high e string 12th fret)

STRUM_DELAY_S = 0.008   # 8ms between strings (simulates strumming)


def midi_to_freq(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def note_name_to_midi(name: str) -> int:
    """'G3' → 55, 'A2' → 45"""
    pc_str = name[:-1]
    octave = int(name[-1])
    return 12 * (octave + 1) + NOTE_INDEX[pc_str]


def pluck(freq: float, duration: float, sample_rate: int = SAMPLE_RATE,
          decay: float = 5.0, seed: int | None = None) -> np.ndarray:
    """
    Additive synthesis with exponential decay — guitar-like timbre,
    fully vectorised (no Python loop). Fast enough for real-time tests.
    Uses a fixed seed for deterministic output.
    """
    rng = np.random.default_rng(seed if seed is not None else int(freq * 1000))
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    for k in range(1, 9):
        amp = float(rng.uniform(0.3, 1.0)) / k
        sig += amp * np.sin(2 * np.pi * freq * k * t)
    sig *= np.exp(-decay * t)
    return sig.astype(np.float32)


def chord_audio(chord_name: str, duration: float = 2.0,
                sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """
    Synthesize a strummed chord.
    All chord tones present in the guitar range are plucked with a
    slight strum delay to mimic a real strum.
    """
    canonical = parse_chord(chord_name)
    for note in sorted(NOTE_INDEX, key=len, reverse=True):
        if canonical.startswith(note):
            root_pc = NOTE_INDEX[note]
            quality = canonical[len(note):]
            break

    chord_pcs = {(root_pc + i) % 12 for i in CHORD_INTERVALS[quality]}
    midi_notes = [m for m in range(MIDI_LOW, MIDI_HIGH + 1) if m % 12 in chord_pcs]

    n_samples = int(sample_rate * duration)
    out = np.zeros(n_samples, dtype=np.float32)

    for i, midi in enumerate(midi_notes):
        freq = midi_to_freq(midi)
        delay = int(sample_rate * i * STRUM_DELAY_S)
        sig = pluck(freq, duration, sample_rate)
        end = min(n_samples, delay + len(sig))
        out[delay:end] += sig[:end - delay]

    if len(out) == 0:
        return out
    peak = np.abs(out).max()
    if peak > 0:
        out = out / peak * 0.8
    return out


def note_audio(note_name: str, duration: float = 1.5,
               sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a single plucked note, e.g. 'G3', 'A2'."""
    midi = note_name_to_midi(note_name)
    sig = pluck(midi_to_freq(midi), duration, sample_rate)
    peak = np.abs(sig).max()
    if peak > 0:
        sig = sig / peak * 0.8
    return sig
