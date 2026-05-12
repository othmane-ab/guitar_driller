"""
Guitar chord change session manager.

Usage:
  python chord_session.py --add-song "Wonderwall" --pairs "Em G" "G D" "Em C" "C D"
  python chord_session.py --song "Wonderwall"
  python chord_session.py --train [--time 10]
  python chord_session.py --pair G C [--time 60]
  python chord_session.py --stats
  python chord_session.py --songs
"""

import argparse
import sys
import threading
import time

import numpy as np
import sounddevice as sd
import librosa

from drills.chord_change_drill import (
    ChordChangeDrill, CPM_WEAK, CPM_STRONG,
    ALL_TEMPLATES, SAMPLE_RATE, BLOCK_SIZE, WINDOW_SIZE,
    WINDOW_SECONDS, RMS_THRESHOLD, CONFIDENCE_THRESHOLD,
    parse_chord,
)
from data.progress import (
    add_song, get_songs, record_session,
    song_pairs_ranked, all_pairs_ranked,
    classify_pair, drill_duration, pair_median_cpm, stats_table,
    pair_detection_rate, pair_done_today,
)
from data.chord_fingerings import format_pair
from recordings import recording_wrap

STRENGTH_LABEL = {'weak': '🔴', 'medium': '🟡', 'strong': '🟢'}
STRENGTH_LABEL_PLAIN = {'weak': '[weak]  ', 'medium': '[medium]', 'strong': '[strong]'}


def _end_beep():
    """Two short beeps to signal that the drill timer has ended."""
    sr = 22050
    t = np.linspace(0, 0.15, int(sr * 0.15), endpoint=False)
    tone = (np.sin(2 * np.pi * 880 * t) * np.exp(-t * 20) * 0.6).astype(np.float32)
    silence = np.zeros(int(sr * 0.08), dtype=np.float32)
    signal = np.concatenate([tone, silence, tone])
    sd.play(signal, samplerate=sr)
    sd.wait()


def _label(strength: str) -> str:
    return STRENGTH_LABEL_PLAIN[strength]


def _bar(cpm: float | None, width: int = 20) -> str:
    if cpm is None:
        return '─' * width + '  (no data)'
    filled = min(int(cpm / CPM_STRONG * width), width)
    return '█' * filled + '░' * (width - filled) + f'  {cpm:.0f} CPM'


def _calibrate_chord(target: str, timeout_s: int = 8) -> bool:
    """
    Listen for target chord. Returns True if detected cleanly, False on timeout.
    Restricted to just the target chord so any clear strum registers.
    """
    tmpl = ALL_TEMPLATES[target]
    buf = np.zeros(WINDOW_SIZE, dtype=np.float32)
    chunk_holder = [None]
    lock = threading.Lock()
    event = threading.Event()

    def cb(indata, *_):
        with lock:
            chunk_holder[0] = indata[:, 0].astype(np.float32).copy()
        event.set()

    detected = False
    deadline = time.monotonic() + timeout_s

    with sd.InputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                        channels=1, callback=cb):
        while time.monotonic() < deadline:
            event.wait(timeout=0.1)
            event.clear()
            with lock:
                chunk = chunk_holder[0]
            if chunk is None:
                continue

            buf = np.roll(buf, -len(chunk))
            buf[-len(chunk):] = chunk

            rms = float(np.sqrt(np.mean(buf ** 2)))
            if rms < RMS_THRESHOLD:
                print(f"\r  Waiting for {target}...  [{deadline - time.monotonic():.0f}s]   ",
                      end='', flush=True)
                continue

            chroma = librosa.feature.chroma_cqt(y=buf, sr=SAMPLE_RATE)
            vec = chroma.mean(axis=1)
            norm = np.linalg.norm(vec)
            if norm == 0:
                continue
            vec /= norm
            conf = float(np.dot(vec, tmpl))

            if conf >= CONFIDENCE_THRESHOLD:
                print(f"\r  {target} detected  conf: {conf:.0%}  ✓          ")
                detected = True
                break
            else:
                print(f"\r  Hearing something but not {target}  conf: {conf:.0%}   ",
                      end='', flush=True)

    if not detected:
        print(f"\r  {target} not detected within {timeout_s}s             ")
    return detected


def _calibrate_pair(chord_a: str, chord_b: str) -> bool:
    """Calibrate both chords. Returns True if both detected."""
    print(f"\n  Calibration — play each chord once when prompted.\n")
    for chord in (chord_a, chord_b):
        print(f"  Play  {chord}  now...")
        ok = _calibrate_chord(chord)
        if not ok:
            retry = input(f"  {chord} wasn't detected. Retry? [Y/n]: ").strip().lower()
            if retry == 'n':
                return False
            print(f"  Play  {chord}  again...")
            ok = _calibrate_chord(chord)
            if not ok:
                print(f"  Skipping — check your signal and try again.")
                return False
        time.sleep(0.5)
    print("  Both chords detected. Starting drill...\n")
    return True


def _run_pair(chord_a: str, chord_b: str, duration_s: int):
    strength = classify_pair(chord_a, chord_b)
    median_cpm = pair_median_cpm(chord_a, chord_b)

    print(f"\n{'─' * 40}")
    print(f"  {chord_a} ↔ {chord_b}   {_label(strength)}")
    print(f"  History: {_bar(median_cpm)}")
    print(f"  Duration: {duration_s}s")
    print(f"{'─' * 40}")

    diagram = format_pair(chord_a, chord_b)
    if diagram:
        print()
        print(diagram)
        print()

    if not _calibrate_pair(chord_a, chord_b):
        print("  Skipping this pair.")
        return None

    print("  Go!")
    print("  Waiting for first chord...")

    last_display: dict = {'chord': None, 'changes': 0}

    def on_change(chord, conf, changes, elapsed):
        last_display['chord'] = chord
        last_display['changes'] = changes
        remaining = duration_s - elapsed
        print(
            f"\r  {chord:<6} conf:{conf:.0%}  "
            f"changes: {changes}  "
            f"CPM: {changes / max(elapsed / 60, 0.01):.0f}  "
            f"[{remaining:.0f}s left]    ",
            end='', flush=True
        )

    def on_tick(elapsed, remaining):
        changes = last_display['changes']
        print(
            f"\r  {'...':<6}              "
            f"changes: {changes}  "
            f"CPM: {changes / max(elapsed / 60, 0.01):.0f}  "
            f"[{remaining:.0f}s left]    ",
            end='', flush=True
        )

    rec_info: dict = {}
    base_factory = lambda cb: sd.InputStream(
        samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=cb
    )
    label = f'chord_{chord_a}+{chord_b}'
    stream_factory = recording_wrap(base_factory, label, SAMPLE_RATE, out=rec_info)

    drill = ChordChangeDrill([chord_a, chord_b], duration_s=duration_s)
    result = drill.run(on_change=on_change, on_tick=on_tick, stream_factory=stream_factory)
    _end_beep()

    detected = result['changes']
    print(f"\n\n  Result: {detected} changes  "
          f"→ {result['cpm']} CPM  "
          f"avg conf: {result['avg_conf']:.0%}")

    reported = detected
    cpm = result['cpm']
    try:
        raw = input(f"  Your count? [Enter to accept {detected}]: ").strip()
        if raw.isdigit():
            reported = int(raw)
            cpm = round(reported / (result['duration_s'] / 60))
            print(f"  Using your count: {reported} changes → {cpm} CPM  "
                  f"(detector caught {detected / reported:.0%})")
    except (EOFError, KeyboardInterrupt):
        pass

    wav_name = rec_info['path'].name if rec_info.get('path') else None
    record_session(
        chord_a, chord_b, cpm, result['avg_conf'], result['duration_s'],
        detected_changes=detected,
        reported_changes=reported if reported != detected else None,
        recording=wav_name,
    )

    new_median = pair_median_cpm(chord_a, chord_b)
    det_rate = pair_detection_rate(chord_a, chord_b)
    rate_str = f'  detection rate {det_rate:.0%}' if det_rate is not None else ''
    print(f"  Updated median: {_bar(new_median)}{rate_str}")

    return result


def cmd_add_song(args):
    pairs = []
    for p in args.pairs:
        parts = p.strip().split()
        if len(parts) != 2:
            print(f"Invalid pair '{p}' — expected two chords separated by space.")
            sys.exit(1)
        pairs.append(tuple(parts))
    add_song(args.add_song, pairs)
    print(f"Song '{args.add_song}' saved with {len(pairs)} pairs:")
    for a, b in pairs:
        print(f"  {a} ↔ {b}")


def cmd_song(args):
    try:
        pairs = song_pairs_ranked(args.song)
    except ValueError as e:
        print(e)
        sys.exit(1)

    pending = [(a, b) for a, b in pairs if not pair_done_today(a, b)]
    done_today = [(a, b) for a, b in pairs if pair_done_today(a, b)]

    print(f"\n  Song: {args.song}  ({len(pairs)} pairs, weakest first)\n")
    if done_today:
        print(f"  Already done today: {', '.join(f'{a}+{b}' for a, b in done_today)}")
    if not pending:
        print("  All pairs done today. Nothing left to practice.")
        return
    total = sum(drill_duration(a, b) for a, b in pending)
    print(f"  Remaining: {len(pending)} pairs  ~{total // 60}m {total % 60}s\n")

    input("  Press Enter to start...")

    for chord_a, chord_b in pending:
        duration_s = drill_duration(chord_a, chord_b)
        _run_pair(chord_a, chord_b, duration_s)
        if (chord_a, chord_b) != pending[-1]:
            input("\n  Press Enter for next pair...")

    print("\n  Session complete.")


def cmd_train(args):
    time_limit_s = (args.time or 10) * 60
    pairs = all_pairs_ranked()

    if not pairs:
        print("No pairs found. Add a song first with --add-song.")
        sys.exit(1)

    print(f"\n  Free training — {args.time or 10} min session")
    print(f"  {len(pairs)} pairs known, weakest first\n")

    elapsed_total = 0.0
    for chord_a, chord_b in pairs:
        if elapsed_total >= time_limit_s:
            break
        if pair_done_today(chord_a, chord_b):
            print(f"  {chord_a} ↔ {chord_b}  already done today, skipping.")
            continue
        duration_s = min(drill_duration(chord_a, chord_b), int(time_limit_s - elapsed_total))
        if duration_s < 10:
            break
        t0 = time.monotonic()
        result = _run_pair(chord_a, chord_b, duration_s)
        elapsed_total += time.monotonic() - t0
        if result is None:
            continue
        remaining_min = (time_limit_s - elapsed_total) / 60
        print(f"  Session time remaining: {remaining_min:.1f} min")
        if elapsed_total < time_limit_s and (chord_a, chord_b) != pairs[-1]:
            input("\n  Press Enter for next pair (or Ctrl+C to stop)...")

    print("\n  Session complete.")


def cmd_pair(args):
    try:
        duration_s = args.time or 60
        _run_pair(args.pair[0], args.pair[1], duration_s)
    except ValueError as e:
        print(e)
        sys.exit(1)


def cmd_stats(args):
    rows = stats_table()
    if not rows:
        print("No history yet.")
        return

    print(f"\n  {'Pair':<10} {'Strength':<10} {'Median CPM':<12} {'Trend':<8} "
          f"{'Last CPM':<10} {'Conf':<8} {'Sessions':<10} {'Date'}")
    print('  ' + '─' * 78)
    for r in rows:
        trend_str = f"+{r['trend']:.1f}" if r['trend'] >= 0 else f"{r['trend']:.1f}"
        print(
            f"  {r['pair']:<10} {_label(r['strength']):<10} "
            f"{r['median_cpm']:<12} {trend_str:<8} "
            f"{r['last_cpm']:<10} {r['last_conf']:<8} "
            f"{r['sessions']:<10} {r['last_date']}"
        )
    print()


def cmd_songs(args):
    songs = get_songs()
    if not songs:
        print("No songs added yet.")
        return
    for name, data in songs.items():
        print(f"\n  {name}")
        for a, b in data['pairs']:
            strength = classify_pair(a, b)
            cpm = pair_median_cpm(a, b)
            print(f"    {a} ↔ {b}  {_label(strength)}  {_bar(cpm, width=15)}")


def main():
    parser = argparse.ArgumentParser(description='Guitar chord change session')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--add-song', metavar='NAME', help='add a new song')
    group.add_argument('--song', metavar='NAME', help='practice a song (weakest pairs first)')
    group.add_argument('--train', action='store_true', help='free training session across all pairs')
    group.add_argument('--pair', nargs=2, metavar='CHORD', help='practice a specific pair')
    group.add_argument('--stats', action='store_true', help='show progress stats')
    group.add_argument('--songs', action='store_true', help='list all songs')

    parser.add_argument('--pairs', nargs='+', metavar='"A B"',
                        help='chord pairs for --add-song, e.g. "Em G" "G D"')
    parser.add_argument('--time', type=int, metavar='MIN',
                        help='session time limit in minutes (--train) or seconds (--pair)')

    args = parser.parse_args()

    try:
        if args.add_song:
            cmd_add_song(args)
        elif args.song:
            cmd_song(args)
        elif args.train:
            cmd_train(args)
        elif args.pair:
            cmd_pair(args)
        elif args.stats:
            cmd_stats(args)
        elif args.songs:
            cmd_songs(args)
    except KeyboardInterrupt:
        print("\n\n  Stopped.")


if __name__ == '__main__':
    main()
