"""
Pure logic unit tests — no audio, no hardware.
"""

import pytest
from drills.chord_change_drill import pair_key, parse_chord, CPM_WEAK, CPM_STRONG


# ── pair_key ──────────────────────────────────────────────────────────────────

def test_pair_key_unordered():
    assert pair_key('G', 'C') == pair_key('C', 'G')
    assert pair_key('Am', 'Em') == pair_key('Em', 'Am')
    assert pair_key('Fmaj7', 'G') == pair_key('G', 'Fmaj7')


def test_pair_key_format():
    assert pair_key('C', 'G') == 'C-G'
    assert pair_key('G', 'Am') == 'Am-G'


def test_pair_key_same_chord():
    assert pair_key('G', 'G') == 'G-G'


# ── parse_chord ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name,expected", [
    ('G', 'G'), ('C', 'C'), ('D', 'D'), ('A', 'A'), ('E', 'E'), ('F', 'F'),
    ('Am', 'Am'), ('Em', 'Em'), ('Dm', 'Dm'),
    ('Fmaj7', 'Fmaj7'), ('Em7', 'Em7'), ('Am7', 'Am7'),
    ('Cadd9', 'Cadd9'), ('Dsus4', 'Dsus4'), ('Asus2', 'Asus2'),
    ('E5', 'E5'), ('A5', 'A5'),
])
def test_parse_chord_valid(name, expected):
    assert parse_chord(name) == expected


def test_parse_chord_invalid():
    with pytest.raises(ValueError):
        parse_chord('Xyz')


def test_parse_chord_unknown_quality():
    with pytest.raises(ValueError):
        parse_chord('Gadd11')


# ── CPM constants ─────────────────────────────────────────────────────────────

def test_cpm_thresholds():
    assert CPM_WEAK == 30
    assert CPM_STRONG == 50
    assert CPM_WEAK < CPM_STRONG
