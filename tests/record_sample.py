"""
Record a real guitar sample for use in tests.

Usage:
  python tests/record_sample.py G           # record chord G
  python tests/record_sample.py Am
  python tests/record_sample.py --note G3   # record single note
  python tests/record_sample.py --list      # show recorded samples
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import numpy as np
import sounddevice as sd
import soundfile as sf
from drills.chord_change_drill import SAMPLE_RATE

SAMPLES_DIR = Path(__file__).parent / 'samples'
RECORD_SECONDS = 3


def record(filename: str, label: str):
    SAMPLES_DIR.mkdir(exist_ok=True)
    path = SAMPLES_DIR / filename

    print(f"\n  Recording '{label}' ({RECORD_SECONDS}s) — let the chord/note ring out fully.")
    print("  Press Enter when ready, then play immediately...")
    input()

    print("  Recording", end='', flush=True)
    audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype='float32')
    for _ in range(RECORD_SECONDS):
        sd.sleep(1000)
        print('.', end='', flush=True)
    sd.wait()
    print()

    audio = audio[:, 0]
    peak = np.abs(audio).max()
    if peak < 0.01:
        print("  Warning: very quiet signal — check your input device.")
    else:
        print(f"  Peak level: {peak:.3f}")

    sf.write(str(path), audio, SAMPLE_RATE)
    print(f"  Saved → {path.relative_to(Path(__file__).parent.parent)}\n")


def list_samples():
    wavs = sorted(SAMPLES_DIR.glob('*.wav'))
    if not wavs:
        print("  No samples recorded yet.")
    else:
        print(f"  {len(wavs)} recorded sample(s):")
        for w in wavs:
            size_kb = w.stat().st_size // 1024
            print(f"    {w.name:<25}  {size_kb} KB")


def main():
    parser = argparse.ArgumentParser(description='Record guitar samples for testing')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('chord', nargs='?', metavar='CHORD',
                       help='chord name e.g. G, Am, Cadd9')
    group.add_argument('--note', metavar='NOTE',
                       help='single note e.g. G3, A2')
    group.add_argument('--list', action='store_true',
                       help='list recorded samples')
    args = parser.parse_args()

    if args.list:
        list_samples()
    elif args.note:
        record(f"note_{args.note}.wav", args.note)
    else:
        record(f"{args.chord}.wav", args.chord)


if __name__ == '__main__':
    main()
