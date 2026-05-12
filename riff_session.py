"""
Riff drill session.

Usage:
  python riff_session.py --add "Smoke on the Water intro" --song "Smoke on the Water" \\
      --notes "G3:4:5" "Bb3:4:8" "C4:4:10" "G3:4:5" "Bb3:4:8" "Db4:4:11" "C4:4:10"

  python riff_session.py --play "Smoke on the Water intro"
  python riff_session.py --stats
  python riff_session.py --list
"""

import argparse
import curses
import sys
import threading
import time

import numpy as np
import sounddevice as sd

from detector import NoteDetector, SAMPLE_RATE, BLOCK_SIZE
from drills.riff_drill import RiffDrill, RiffNote, NoteResult
from data.progress import (
    add_riff, get_riff, get_riffs, record_riff_session,
    riff_history, riff_median_accuracy, riff_weak_transitions, riff_stats_table,
)

STRINGS = {1: 'e', 2: 'B', 3: 'G', 4: 'D', 5: 'A', 6: 'E'}
TAB_COLS = 3   # width of each fret cell in tab display
CALIBRATION_GUIDED_MAX = 10  # use riff notes as calibration targets when riff is this long or shorter


def _parse_note_arg(s: str) -> RiffNote:
    """Parse 'G3:4:5' → RiffNote(note='G3', string=4, fret=5)."""
    parts = s.split(':')
    if len(parts) != 3:
        raise ValueError(f"Invalid note format '{s}'. Expected NOTE:STRING:FRET e.g. G3:4:5")
    note, string, fret = parts[0], int(parts[1]), int(parts[2])
    return RiffNote(note=note, string=string, fret=fret)


def _build_tab_lines(notes: list[RiffNote], current_idx: int,
                     results: list[NoteResult | None]) -> list[str]:
    """Build a 6-line tab display with cursor and result markers."""
    n = len(notes)
    lines = []
    for s in range(1, 7):
        label = STRINGS[s]
        cells = []
        for i, rn in enumerate(notes):
            if rn.string == s:
                fret_str = str(rn.fret).center(TAB_COLS, '-')
                if i == current_idx:
                    fret_str = f'[{str(rn.fret).center(TAB_COLS - 2, "-")}]'
                elif i < len(results) and results[i] is not None:
                    r = results[i]
                    marker = '✓' if r.correct else '✗'
                    fret_str = f'{marker}{str(rn.fret).center(TAB_COLS - 1, "-")}'
            else:
                fret_str = '-' * TAB_COLS
            cells.append(fret_str)
        lines.append(f"  {label} |{'|'.join(cells)}|")
    return lines


def _render(stdscr, riff_name: str, notes: list[RiffNote],
            current_idx: int, results: list[NoteResult | None],
            last_result: NoteResult | None):
    stdscr.erase()
    h, w = stdscr.getmaxyx()
    row = 0

    def put(text, attr=0):
        nonlocal row
        if row < h - 1:
            stdscr.addstr(row, 0, text[:w - 1], attr)
            row += 1

    put(f"  {riff_name}", curses.A_BOLD)
    put('')

    # tab
    tab_lines = _build_tab_lines(notes, current_idx, results)
    for line in tab_lines:
        put(line)
    put('')

    # current target
    if current_idx < len(notes):
        target = notes[current_idx]
        put(f"  Current:  {target.note}   (string {target.string}, fret {target.fret})",
            curses.A_BOLD)
        next_note = notes[current_idx + 1] if current_idx + 1 < len(notes) else None
        if next_note:
            put(f"  Next:     {next_note.note}   (string {next_note.string}, fret {next_note.fret})")
        put('')

    # last result feedback
    if last_result:
        if last_result.correct:
            t = f"  ✓  {last_result.got}"
            if last_result.transition_ms:
                t += f"   {last_result.transition_ms:.0f} ms"
            put(t, curses.A_BOLD)
        else:
            got_str = last_result.got or 'nothing'
            put(f"  ✗  got {got_str}, expected {last_result.target}", curses.A_BOLD)
        put('')

    # transition log
    completed = [r for r in results if r is not None]
    if len(completed) > 1:
        put('  Transitions:')
        for i in range(1, len(completed)):
            r = completed[i]
            prev = completed[i - 1].target
            marker = '✓' if r.correct else '✗'
            t_str = f"{r.transition_ms:.0f} ms" if r.transition_ms else '---'
            put(f"    {prev} → {r.target}   {t_str}  {marker}")

    stdscr.refresh()


def _calibrate(stdscr, riff_notes: list[RiffNote] | None = None) -> bool:
    """
    Live mic calibration screen. Shows RMS level bar and detected notes.

    If riff_notes has ≤ 6 notes, asks the user to play each one in order so
    the detector warms up on the actual riff notes.
    Otherwise falls back to "play any 3 notes".

    Returns True when the user confirms ready, False if they press q to cancel.
    """
    targets: list[str] = []
    if riff_notes and len(riff_notes) <= CALIBRATION_GUIDED_MAX:
        targets = [n.note for n in riff_notes]
        guided = True
    else:
        guided = False
    TARGET = len(targets) if guided else 3

    rms_ref = [0.0]
    detections: list[tuple[str, float, bool]] = []  # (detected, conf, correct)
    lock = threading.Lock()

    def factory(inner_cb):
        def wrapper(indata, *args):
            with lock:
                rms_ref[0] = float(np.sqrt(np.mean(indata[:, 0] ** 2)))
            inner_cb(indata, *args)

        class _Cm:
            def __enter__(self):
                self._s = sd.InputStream(
                    samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                    channels=1, callback=wrapper,
                )
                self._s.start()
                return self
            def __exit__(self, *_):
                self._s.stop()
                self._s.close()

        return _Cm()

    detector = NoteDetector()
    detector.start(stream_factory=factory)

    curses.curs_set(0)
    stdscr.nodelay(True)
    ready = False

    try:
        while True:
            detection = detector.get(timeout=0.05)
            if detection:
                note, conf, _ = detection
                idx = len(detections)
                correct = (note == targets[idx]) if guided and idx < len(targets) else True
                detections.append((note, conf, correct))
                detector.flush()

            stdscr.erase()
            h, w = stdscr.getmaxyx()
            row = 0

            def put(text, attr=0):
                nonlocal row
                if row < h - 1:
                    stdscr.addstr(row, 0, text[:w - 1], attr)
                    row += 1

            put('  Calibration', curses.A_BOLD)
            put('')

            with lock:
                rms = rms_ref[0]
            filled = min(30, int(rms / 0.08 * 30))
            bar = '█' * filled + '·' * (30 - filled)
            level_label = 'good' if rms > 0.015 else 'low ' if rms > 0.002 else 'none'
            put(f'  Signal  [{bar}]  {level_label}')
            put('')

            done = len(detections) >= TARGET

            if guided:
                put('  Play each riff note in order:')
                put('')
                for i, t in enumerate(targets):
                    if i < len(detections):
                        got, conf, correct = detections[i]
                        marker = '✓' if correct else '✗'
                        rn = riff_notes[i]
                        put(f'    {marker}  {t:<5}  got {got:<5}  conf {conf:.2f}'
                            f'  (str {rn.string} fret {rn.fret})')
                    elif i == len(detections):
                        rn = riff_notes[i]
                        put(f'    →  {t:<5}  play now  (str {rn.string} fret {rn.fret})',
                            curses.A_BOLD)
                    else:
                        rn = riff_notes[i]
                        put(f'       {t:<5}  (str {rn.string} fret {rn.fret})')
            else:
                put(f'  Play any note  ({len(detections)}/{TARGET} detected)')
                for note, conf, _ in detections[-TARGET:]:
                    put(f'    {note:<5}  conf {conf:.2f}')

            put('')
            if done:
                put('  Mic OK — press Enter to start  or  q to cancel.',
                    curses.A_BOLD)
            else:
                put('  [q] cancel')

            stdscr.refresh()

            key = stdscr.getch()
            if key == ord('q'):
                break
            if key in (ord('\n'), ord('\r'), curses.KEY_ENTER) and done:
                ready = True
                break

    finally:
        detector.stop()

    return ready


def _play_riff(stdscr, riff_name: str, notes: list[RiffNote]):
    if not _calibrate(stdscr, notes):
        return None, {}

    curses.curs_set(0)
    stdscr.nodelay(True)

    results: list[NoteResult | None] = [None] * len(notes)
    last_result = None
    current_idx = 0

    def on_note_result(idx, result, next_note):
        nonlocal current_idx, last_result
        results[idx] = result
        last_result = result
        current_idx = idx + 1
        _render(stdscr, riff_name, notes, current_idx, results, last_result)

    _render(stdscr, riff_name, notes, current_idx, results, None)

    from recordings import recording_wrap
    from detector import SAMPLE_RATE as _SR, BLOCK_SIZE as _BS

    rec_info: dict = {}
    safe_name = riff_name.replace(' ', '_')
    base_factory = lambda cb: sd.InputStream(
        samplerate=_SR, blocksize=_BS, channels=1, callback=cb
    )
    stream_factory = recording_wrap(base_factory, f'riff_{safe_name}', _SR, out=rec_info)

    drill = RiffDrill(notes)
    riff_result = drill.run(on_note_result=on_note_result, stream_factory=stream_factory)

    # final screen
    stdscr.nodelay(False)
    stdscr.erase()
    h, w = stdscr.getmaxyx()
    row = 0

    def put(text, attr=0):
        nonlocal row
        if row < h - 1:
            stdscr.addstr(row, 0, text[:w - 1], attr)
            row += 1

    put(f"  {riff_name} — result", curses.A_BOLD)
    put('')
    put(f"  Accuracy:        {riff_result.accuracy:.0%}  "
        f"({sum(1 for r in riff_result.note_results if r.correct)}/{len(notes)})")
    if riff_result.avg_transition_ms:
        put(f"  Avg transition:  {riff_result.avg_transition_ms:.0f} ms")
    put('')
    put('  Transitions:')
    for i, r in enumerate(riff_result.note_results):
        if i == 0:
            continue
        prev = riff_result.note_results[i - 1].target
        marker = '✓' if r.correct else '✗'
        t_str = f"{r.transition_ms:.0f} ms" if r.transition_ms else '---'
        slow = '  ← slow' if r.transition_ms and r.transition_ms > 800 else ''
        put(f"    {prev} → {r.target}   {t_str}  {marker}{slow}")
    put('')
    put('  Press any key to continue.')
    stdscr.refresh()
    stdscr.nodelay(False)
    stdscr.getch()

    return riff_result, rec_info


def cmd_add(args):
    try:
        notes = [_parse_note_arg(n) for n in args.notes]
    except ValueError as e:
        print(e)
        sys.exit(1)

    note_dicts = [{'note': n.note, 'string': n.string, 'fret': n.fret} for n in notes]
    add_riff(args.add, note_dicts, song_name=args.song)
    print(f"Riff '{args.add}' saved ({len(notes)} notes).")
    if args.song:
        print(f"Linked to song '{args.song}'.")


def cmd_play(args):
    note_dicts = get_riff(args.play)
    if not note_dicts:
        print(f"Riff '{args.play}' not found. Use --list to see available riffs.")
        sys.exit(1)

    notes = [RiffNote(**d) for d in note_dicts]

    def run(stdscr):
        return _play_riff(stdscr, args.play, notes)

    riff_result, rec_info = curses.wrapper(run)
    if riff_result is None:
        return  # cancelled at calibration

    wav_name = rec_info['path'].name if rec_info.get('path') else None
    record_riff_session(
        args.play,
        riff_result.accuracy,
        riff_result.avg_transition_ms,
        riff_result.transitions,
        recording=wav_name,
    )

    # show weak transitions
    weak = riff_weak_transitions(args.play)
    if weak:
        print(f"\n  Slowest transitions for '{args.play}':")
        for transition, ms in weak[:3]:
            a, b = transition.split('-', 1)
            print(f"    {a} → {b}   {ms:.0f} ms")


def cmd_stats(args):
    rows = riff_stats_table()
    if not rows:
        print("No riff history yet.")
        return
    print(f"\n  {'Riff':<30} {'Sessions':<10} {'Median acc':<12} "
          f"{'Last acc':<10} {'Avg ms':<10} {'Slowest transition':<25} {'Date'}")
    print('  ' + '─' * 100)
    for r in rows:
        slow = ''
        if r['slowest_transition']:
            t, ms = r['slowest_transition']
            a, b = t.split('-', 1)
            slow = f"{a}→{b} {ms:.0f}ms"
        avg = f"{r['avg_transition_ms']} ms" if r['avg_transition_ms'] else '-'
        print(f"  {r['riff']:<30} {r['sessions']:<10} {r['median_accuracy']:<12} "
              f"{r['last_accuracy']:<10} {avg:<10} {slow:<25} {r['last_date']}")
    print()


def cmd_list(args):
    riffs = get_riffs()
    if not riffs:
        print("No riffs added yet.")
        return
    for name, data in riffs.items():
        notes = data['notes']
        acc = riff_median_accuracy(name)
        acc_str = f"{acc:.0%}" if acc else 'not practiced'
        print(f"\n  {name}  ({len(notes)} notes)  {acc_str}")
        for n in notes:
            print(f"    string {n['string']} fret {n['fret']:>2}  →  {n['note']}")


def main():
    parser = argparse.ArgumentParser(description='Guitar riff drill session')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--add', metavar='NAME', help='add a new riff')
    group.add_argument('--play', metavar='NAME', help='play a riff drill')
    group.add_argument('--stats', action='store_true', help='show riff progress stats')
    group.add_argument('--list', action='store_true', help='list all riffs')

    parser.add_argument('--notes', nargs='+', metavar='NOTE:STRING:FRET',
                        help='notes for --add, e.g. G3:4:5 Bb3:4:8 C4:4:10')
    parser.add_argument('--song', metavar='NAME',
                        help='link riff to a song (used with --add)')

    args = parser.parse_args()

    if args.add:
        if not args.notes:
            print("--add requires --notes")
            sys.exit(1)
        cmd_add(args)
    elif args.play:
        cmd_play(args)
    elif args.stats:
        cmd_stats(args)
    elif args.list:
        cmd_list(args)


if __name__ == '__main__':
    main()
