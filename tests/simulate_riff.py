"""
Riff drill simulation — runs RiffDrill with synthetic note audio.

Usage:
  python tests/simulate_riff.py "E Minor Pentatonic"
  python tests/simulate_riff.py "E Minor Pentatonic" --audible
  python tests/simulate_riff.py "Smoke on the Water" --audible --duration 1.0
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import threading
import time
import numpy as np
import sounddevice as sd

from drills.riff_drill import RiffDrill, RiffNote
from drills.chord_change_drill import SAMPLE_RATE
from detector import BLOCK_SIZE
from data.progress import get_riff
from tests.audio_source import get_note_audio


class SyntheticNoteStream:
    """
    Feeds a sequence of notes into NoteDetector's callback.
    Inserts silence gaps between notes so _require_silence clears correctly.
    """

    def __init__(self, callback, note_names: list[str],
                 note_duration: float = 0.8,
                 gap_duration: float = 0.4,
                 sample_rate: int = SAMPLE_RATE,
                 block_size: int = BLOCK_SIZE,
                 speed: float = 1.0,
                 audible: bool = False):
        self._callback = callback
        self._sample_rate = sample_rate
        self._block_size = block_size
        self._speed = speed
        self._audible = audible
        self._stop = threading.Event()
        self._thread = None

        # Pre-build: warmup silence + note audio + silence gap for each note
        warmup = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
        segments = [warmup]
        for name in note_names:
            segments.append(get_note_audio(name, note_duration, sample_rate))
            segments.append(np.zeros(int(sample_rate * gap_duration), dtype=np.float32))
        self._full = np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)

    def __enter__(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._audible:
            sd.stop()

    def _run(self):
        if self._audible:
            sd.play(self._full, samplerate=self._sample_rate)

        sleep_per_block = self._block_size / self._sample_rate / self._speed
        pos = 0
        while pos < len(self._full) and not self._stop.is_set():
            chunk = self._full[pos: pos + self._block_size]
            if len(chunk) < self._block_size:
                chunk = np.pad(chunk, (0, self._block_size - len(chunk)))
            self._callback(chunk.reshape(-1, 1), None, None, None)
            pos += self._block_size
            time.sleep(sleep_per_block)


def main():
    parser = argparse.ArgumentParser(description='Simulate riff drill with synthetic audio')
    parser.add_argument('riff', metavar='RIFF', help='riff name e.g. "E Minor Pentatonic"')
    parser.add_argument('--audible', action='store_true', help='play audio through speakers')
    parser.add_argument('--duration', type=float, default=0.8,
                        help='note duration in seconds (default 0.8)')
    parser.add_argument('--gap', type=float, default=0.4,
                        help='silence gap between notes in seconds (default 0.4)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='stream speed multiplier')
    args = parser.parse_args()

    notes_data = get_riff(args.riff)
    if not notes_data:
        print(f"  Riff '{args.riff}' not found.")
        print("  Available riffs: E Minor Pentatonic, Smoke on the Water, TNT, ...")
        sys.exit(1)

    notes = [RiffNote(**n) for n in notes_data]
    note_names = [n.note for n in notes]

    print(f"\n  Riff: {args.riff}")
    print(f"  Notes: {' → '.join(note_names)}")
    print(f"  Duration per note: {args.duration}s  gap: {args.gap}s")
    if args.audible:
        print("  Audio: playing through speakers")
    print()

    drill = RiffDrill(notes, timeout_per_note=args.duration + args.gap + 1.5)

    def on_result(i, result, next_note):
        icon = '✓' if result.correct else '✗'
        got = result.got or '—'
        trans = f"  {result.transition_ms:.0f}ms" if result.transition_ms else ''
        print(f"  [{i+1}/{len(notes)}] {icon}  target: {result.target:<5}  got: {got:<5}{trans}")

    speed, audible, dur, gap = args.speed, args.audible, args.duration, args.gap
    riff_result = drill.run(
        on_note_result=on_result,
        stream_factory=lambda cb: SyntheticNoteStream(
            cb, note_names,
            note_duration=dur, gap_duration=gap,
            speed=speed, audible=audible,
        ),
    )

    print(f"\n  Accuracy:    {riff_result.accuracy:.0%}")
    if riff_result.avg_transition_ms:
        print(f"  Avg transition: {riff_result.avg_transition_ms:.0f}ms")
    if riff_result.transitions:
        print("  Transitions:")
        for pair, ms in riff_result.transitions.items():
            print(f"    {pair:<12}  {ms:.0f}ms")
    print()


if __name__ == '__main__':
    main()
