"""
Full drill simulation — runs ChordChangeDrill with synthetic audio.
Useful for manually tuning detection parameters.

Usage:
  python tests/simulate.py --chords G C --cpm 20 --duration 30
  python tests/simulate.py --chords Am G C --cpm 30 --speed 2
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
from drills.chord_change_drill import ChordChangeDrill
from tests.stream import SyntheticStream
from tests.audio_source import source_label


def build_sequence(chords: list[str], cpm: int, duration_s: int) -> list[tuple]:
    spc = 60.0 / cpm  # seconds per change
    sequence, elapsed, i = [], 0.0, 0
    while elapsed < duration_s:
        chord = chords[i % len(chords)]
        dur = min(spc, duration_s - elapsed)
        sequence.append((chord, dur))
        elapsed += dur
        i += 1
    return sequence


def main():
    parser = argparse.ArgumentParser(description='Simulate chord change drill with synthetic audio')
    parser.add_argument('--chords', nargs='+', required=True, metavar='CHORD')
    parser.add_argument('--cpm', type=int, default=20, help='target changes per minute')
    parser.add_argument('--duration', type=int, default=30, help='drill duration in seconds')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='playback speed multiplier (>1 = faster than real time)')
    parser.add_argument('--audible', action='store_true',
                        help='play audio through speakers while simulating')
    args = parser.parse_args()

    sources = {c: source_label(c) for c in args.chords}
    print(f"\n  Simulating: {' ↔ '.join(args.chords)}  at {args.cpm} CPM  for {args.duration}s")
    for c, src in sources.items():
        print(f"    {c}: {src}")
    if args.speed != 1.0:
        print(f"  Speed: {args.speed}x")
    print()

    sequence = build_sequence(args.chords, args.cpm, args.duration)
    drill = ChordChangeDrill(args.chords, duration_s=args.duration)

    def on_change(chord, conf, changes, elapsed):
        print(f"  [{elapsed:5.1f}s]  → {chord:<8}  conf: {conf:.0%}  total: {changes}")

    speed, audible = args.speed, args.audible
    result = drill.run(
        on_change=on_change,
        stream_factory=lambda cb: SyntheticStream(cb, sequence, speed=speed, audible=audible),
    )

    expected = args.cpm * args.duration / 60
    accuracy = result['changes'] / expected * 100 if expected else 0
    print(f"\n  Result:   {result['changes']} changes → {result['cpm']} CPM  "
          f"avg conf: {result['avg_conf']:.0%}")
    print(f"  Expected: ~{expected:.0f} changes at {args.cpm} CPM")
    print(f"  Detection rate: {accuracy:.0f}%\n")


if __name__ == '__main__':
    main()
