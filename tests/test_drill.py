"""
Full drill integration tests using SyntheticStream.
No real hardware needed — scripted chord sequences drive the drill.
"""

import pytest
from drills.chord_change_drill import ChordChangeDrill
from tests.stream import SyntheticStream


def _factory(drill, sequence, speed=8.0):
    """Returns a stream_factory callable for drill.run()."""
    return lambda cb: SyntheticStream(cb, sequence, speed=speed)


def test_drill_counts_changes():
    """10 alternating G/C changes should be counted."""
    chords = ['G', 'C']
    # 1.5s per chord > 0.8s detection window — gives the window time to fill
    sequence = [(c, 1.5) for c in ['G', 'C'] * 10]
    drill = ChordChangeDrill(chords, duration_s=30)
    result = drill.run(stream_factory=_factory(drill, sequence))
    assert result['changes'] >= 8, f"Expected ≥8 changes, got {result['changes']}"


def test_drill_result_keys():
    sequence = [('G', 0.5), ('C', 0.5)]
    drill = ChordChangeDrill(['G', 'C'], duration_s=1)
    result = drill.run(stream_factory=_factory(drill, sequence))
    assert set(result.keys()) == {'changes', 'cpm', 'avg_conf', 'duration_s'}


def test_drill_zero_changes_on_one_chord():
    """Playing only one chord the whole time → 0 changes."""
    sequence = [('G', 10.0)]
    drill = ChordChangeDrill(['G', 'C'], duration_s=10)
    result = drill.run(stream_factory=_factory(drill, sequence))
    assert result['changes'] == 0


def test_drill_cpm_reasonable():
    """At ~20 CPM scripted, result should be in a plausible range."""
    chords = ['G', 'C']
    # 3s per chord → 20 CPM, 30s drill → ~10 changes expected
    sequence = [(c, 3.0) for c in chords * 6]
    drill = ChordChangeDrill(chords, duration_s=30)
    result = drill.run(stream_factory=_factory(drill, sequence, speed=4.0))
    assert 5 <= result['changes'] <= 15, f"Unexpected change count: {result['changes']}"


def test_drill_duration_respected():
    """Drill should stop close to the requested duration."""
    # Pre-build a long sequence; stream is stopped by the drill's deadline
    sequence = [('G', 1.5), ('C', 1.5)] * 20
    drill = ChordChangeDrill(['G', 'C'], duration_s=6)
    result = drill.run(stream_factory=_factory(drill, sequence, speed=4.0))
    assert 4 <= result['duration_s'] <= 9
