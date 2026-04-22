"""
Listen to synthesised chords and notes.

Usage:
  python tests/play.py G
  python tests/play.py Am Em G C
  python tests/play.py --note G3
  python tests/play.py --note E2 A2 D3 G3 B3 E4
  python tests/play.py --seq G C Am Em --gap 0.3
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time
import numpy as np
import sounddevice as sd
from drills.chord_change_drill import SAMPLE_RATE
from tests.audio_source import get_chord_audio, get_note_audio, source_label


def play(audio: np.ndarray, label: str):
    print(f"  ♪  {label}")
    sd.play(audio, samplerate=SAMPLE_RATE)
    sd.wait()


def main():
    parser = argparse.ArgumentParser(description='Play synthesised chords or notes')
    parser.add_argument('chords', nargs='*', metavar='CHORD',
                        help='chord names to play e.g. G Am C D')
    parser.add_argument('--note', nargs='+', metavar='NOTE',
                        help='note names to play e.g. E2 A2 D3')
    parser.add_argument('--seq', nargs='+', metavar='CHORD',
                        help='play as a looping sequence')
    parser.add_argument('--gap', type=float, default=0.2,
                        help='silence gap between items in seconds (default 0.2)')
    parser.add_argument('--duration', type=float, default=2.0,
                        help='duration per chord/note in seconds (default 2.0)')
    args = parser.parse_args()

    gap = np.zeros(int(SAMPLE_RATE * args.gap), dtype=np.float32)

    if args.note:
        for name in args.note:
            audio = get_note_audio(name, duration=args.duration)
            play(np.concatenate([audio, gap]), f"{name}  [{source_label(name) if hasattr(source_label, '__call__') else 'synth'}]")

    elif args.seq:
        print("  Playing sequence (Ctrl+C to stop)\n")
        try:
            while True:
                for chord in args.seq:
                    audio = get_chord_audio(chord, duration=args.duration)
                    play(np.concatenate([audio, gap]), chord)
        except KeyboardInterrupt:
            print("\n  Stopped.")

    else:
        targets = args.chords or []
        if not targets:
            parser.print_help()
            return
        for chord in targets:
            audio = get_chord_audio(chord, duration=args.duration)
            src = source_label(chord)
            play(np.concatenate([audio, gap]), f"{chord}  [{src}]")


if __name__ == '__main__':
    main()
