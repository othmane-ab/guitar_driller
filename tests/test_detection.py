"""
Detection unit tests — no real hardware needed.
Uses Karplus-Strong synthesis unless a recorded sample exists in tests/samples/.
"""

import numpy as np
import pytest

from drills.chord_change_drill import ALL_TEMPLATES, CONFIDENCE_THRESHOLD, detect_chord
from tests.audio_source import get_chord_audio, get_note_audio, source_label

COMMON_CHORDS = ['G', 'C', 'Am', 'Em', 'D', 'A', 'Dm', 'Fmaj7']
POWER_CHORDS  = ['E5', 'A5', 'G5']
EXTRA_CHORDS  = ['Cadd9', 'Dsus4', 'Em7']


@pytest.mark.parametrize("chord", COMMON_CHORDS)
def test_detect_common_chord(chord):
    audio = get_chord_audio(chord, duration=1.0)
    templates = {c: ALL_TEMPLATES[c] for c in COMMON_CHORDS}
    detected, conf = detect_chord(audio, templates)
    print(f"  {chord} → {detected}  conf={conf:.2f}  [{source_label(chord)}]")
    assert detected == chord, f"Expected {chord}, got {detected}"
    assert conf >= CONFIDENCE_THRESHOLD


@pytest.mark.parametrize("chord", EXTRA_CHORDS)
def test_detect_extra_chord(chord):
    audio = get_chord_audio(chord, duration=1.0)
    templates = {c: ALL_TEMPLATES[c] for c in EXTRA_CHORDS + COMMON_CHORDS}
    detected, conf = detect_chord(audio, templates)
    print(f"  {chord} → {detected}  conf={conf:.2f}  [{source_label(chord)}]")
    assert detected == chord, f"Expected {chord}, got {detected}"


def test_silence_returns_none():
    audio = np.zeros(22050, dtype=np.float32)
    templates = {c: ALL_TEMPLATES[c] for c in COMMON_CHORDS}
    chord, conf = detect_chord(audio, templates)
    assert chord is None
    assert conf == 0.0


def test_restricted_chord_set():
    """Detection must only return chords from the given set."""
    audio = get_chord_audio('G', duration=1.0)
    templates = {c: ALL_TEMPLATES[c] for c in ['G', 'C']}
    detected, _ = detect_chord(audio, templates)
    assert detected in ('G', 'C')


def test_chord_confidence_above_threshold():
    for chord in COMMON_CHORDS[:4]:
        audio = get_chord_audio(chord, duration=1.0)
        templates = {c: ALL_TEMPLATES[c] for c in COMMON_CHORDS}
        _, conf = detect_chord(audio, templates)
        assert conf >= CONFIDENCE_THRESHOLD, f"{chord} confidence {conf:.2f} below threshold"
