"""
Unified guitar practice session manager.

Usage:
  python session.py notes [--strings 1 2 3] [--frets 0 12]
  python session.py chords --song "Wonderwall"
  python session.py chords --train [--time 10]
  python session.py chords --pair G C [--time 60]
  python session.py riff --play "Smoke on the Water intro"
  python session.py riff --add "Name" --notes "G3:4:5" "Bb3:4:8" [--song "Song"]
  python session.py riff --list
  python session.py add-song "Wonderwall" --pairs "Em G" "G D" "Em C"
  python session.py report [--song "Wonderwall"]
  python session.py stats
"""

import argparse
import curses
import sys
import time

# ── note drill ────────────────────────────────────────────────────────────────
from detector import NoteDetector
from drills.fret_trainer import FretTrainer
import ui as note_ui

# ── chord drill ───────────────────────────────────────────────────────────────
from chord_session import (
    _run_pair, _label, _bar,
    cmd_add_song, cmd_song, cmd_train, cmd_pair,
    cmd_stats as cmd_chord_stats, cmd_songs,
)

# ── riff drill ────────────────────────────────────────────────────────────────
from riff_session import (
    cmd_add as cmd_riff_add,
    cmd_play as cmd_riff_play,
    cmd_stats as cmd_riff_stats,
    cmd_list as cmd_riff_list,
)

# ── persistence ───────────────────────────────────────────────────────────────
from data.progress import (
    record_note_session, weak_notes, note_stats_table,
    stats_table as chord_stats_table,
    riff_stats_table, get_songs, song_riffs,
    riff_median_accuracy, pair_median_cpm, riff_weak_transitions,
    song_pairs_ranked,
)


# ── note drill ────────────────────────────────────────────────────────────────

def run_notes(stdscr, args):
    curses.curs_set(0)
    stdscr.nodelay(True)

    strings = args.strings or list(range(1, 7))
    fret_range = tuple(args.frets) if args.frets else (0, 12)

    detector = NoteDetector()
    drill = FretTrainer(strings=strings, fret_range=fret_range)
    detector.start()

    target = drill.next_target()
    result = None
    show_result_until = 0.0
    session_results = []

    try:
        while True:
            now = time.monotonic()

            if result and now >= show_result_until:
                session_results.append({
                    'note': target.note,
                    'correct': result.correct,
                    'reaction_ms': result.reaction_ms,
                })
                target = drill.next_target()
                detector.flush()
                result = None

            note_ui.render(stdscr, target, result, drill.stats())

            key = stdscr.getch()
            if key == ord('q'):
                break

            if result is None:
                detection = detector.get(timeout=0.05)
                if detection:
                    note, confidence, timestamp = detection
                    result = drill.check(note, timestamp)
                    detector.flush()
                    show_result_until = time.monotonic() + 1.5
    finally:
        detector.stop()

    if session_results:
        record_note_session(session_results)


def cmd_notes(args):
    curses.wrapper(run_notes, args)


# ── report ────────────────────────────────────────────────────────────────────

def cmd_report(args):
    song = args.song

    print()
    if song:
        print(f"  Report — {song}")
        print('  ' + '═' * 50)
        _report_song(song)
    else:
        print("  Full Progress Report")
        print('  ' + '═' * 50)
        _report_all()


def _report_song(song: str):
    songs = get_songs()
    if song not in songs:
        print(f"  Song '{song}' not found.")
        return

    # chord pairs
    pairs = song_pairs_ranked(song)
    if pairs:
        print(f"\n  Chord Changes:")
        for a, b in pairs:
            cpm = pair_median_cpm(a, b)
            label = _label('weak' if not cpm or cpm < 30 else 'medium' if cpm < 50 else 'strong')
            print(f"    {a} ↔ {b}  {label}  {_bar(cpm, width=15)}")

    # riffs
    riffs = song_riffs(song)
    if riffs:
        print(f"\n  Riffs:")
        for riff_name in riffs:
            acc = riff_median_accuracy(riff_name)
            acc_str = f"{acc:.0%}" if acc else 'not practiced'
            weak = riff_weak_transitions(riff_name)
            slow_str = ''
            if weak:
                t, ms = weak[0]
                a, b = t.split('-', 1)
                slow_str = f"  slowest: {a}→{b} {ms:.0f}ms"
            print(f"    {riff_name}  {acc_str}{slow_str}")

    # weak notes
    weak = weak_notes(top_n=5)
    if weak:
        print(f"\n  Weakest Notes (overall):")
        for n in weak:
            reaction = f"  {n['avg_reaction_ms']:.0f}ms" if n['avg_reaction_ms'] else ''
            print(f"    {n['note']:<6}  acc: {n['accuracy']:.0%}{reaction}")
    print()


def _report_all():
    # chord pairs
    chord_rows = chord_stats_table()
    if chord_rows:
        print(f"\n  Chord Pairs ({len(chord_rows)}):")
        for r in chord_rows[:10]:
            trend = f"+{r['trend']:.1f}" if r['trend'] >= 0 else f"{r['trend']:.1f}"
            print(f"    {r['pair']:<10}  {_label(r['strength'])}  "
                  f"median {r['median_cpm']} CPM  trend {trend}  "
                  f"last {r['last_date']}")

    # riffs
    riff_rows = riff_stats_table()
    if riff_rows:
        print(f"\n  Riffs ({len(riff_rows)}):")
        for r in riff_rows:
            print(f"    {r['riff']:<30}  acc {r['last_accuracy']}  "
                  f"sessions {r['sessions']}  last {r['last_date']}")

    # weak notes
    weak = weak_notes(top_n=8)
    if weak:
        print(f"\n  Weakest Notes:")
        for n in weak:
            reaction = f"  {n['avg_reaction_ms']:.0f}ms avg" if n['avg_reaction_ms'] else ''
            print(f"    {n['note']:<6}  acc: {n['accuracy']:.0%}{reaction}")
    print()


# ── stats ─────────────────────────────────────────────────────────────────────

def cmd_stats(args):
    print("\n  === Chord Pairs ===")
    cmd_chord_stats(args)
    print("\n  === Riffs ===")
    cmd_riff_stats(args)
    print("\n  === Notes ===")
    rows = note_stats_table()
    if not rows:
        print("  No note history yet.\n")
    else:
        print(f"  {'Note':<8} {'Sessions':<10} {'Median acc':<12} {'Avg reaction':<14} {'Date'}")
        print('  ' + '─' * 55)
        for r in rows:
            acc = f"{r['median_accuracy']:.0%}" if r['median_accuracy'] else '-'
            rxn = f"{r['avg_reaction_ms']:.0f} ms" if r['avg_reaction_ms'] else '-'
            print(f"  {r['note']:<8} {r['sessions']:<10} {acc:<12} {rxn:<14} {r['last_date']}")
        print()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Guitar practice session',
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = parser.add_subparsers(dest='command', required=True)

    # notes
    p_notes = sub.add_parser('notes', help='random note/fret drill')
    p_notes.add_argument('--strings', nargs='+', type=int, metavar='N',
                         help='strings to include 1-6 (1=high e). default: all')
    p_notes.add_argument('--frets', nargs=2, type=int, metavar=('MIN', 'MAX'),
                         help='fret range. default: 0 12')

    # chords
    p_chords = sub.add_parser('chords', help='chord change drills')
    cg = p_chords.add_mutually_exclusive_group(required=True)
    cg.add_argument('--song', metavar='NAME')
    cg.add_argument('--train', action='store_true')
    cg.add_argument('--pair', nargs=2, metavar='CHORD')
    p_chords.add_argument('--time', type=int, metavar='MIN_OR_SEC')

    # riff
    p_riff = sub.add_parser('riff', help='riff drills')
    rg = p_riff.add_mutually_exclusive_group(required=True)
    rg.add_argument('--play', metavar='NAME')
    rg.add_argument('--add', metavar='NAME')
    rg.add_argument('--list', action='store_true')
    rg.add_argument('--stats', action='store_true')
    p_riff.add_argument('--notes', nargs='+', metavar='NOTE:STRING:FRET')
    p_riff.add_argument('--song', metavar='NAME')

    # add-song
    p_song = sub.add_parser('add-song', help='add a song with chord pairs')
    p_song.add_argument('name', metavar='NAME')
    p_song.add_argument('--pairs', nargs='+', metavar='"A B"', required=True)

    # report
    p_report = sub.add_parser('report', help='comprehensive progress report')
    p_report.add_argument('--song', metavar='NAME')

    # stats
    sub.add_parser('stats', help='full stats across all drill types')

    # songs
    sub.add_parser('songs', help='list songs')

    args = parser.parse_args()

    try:
        if args.command == 'notes':
            cmd_notes(args)
        elif args.command == 'chords':
            if args.song:
                cmd_song(args)
            elif args.train:
                cmd_train(args)
            elif args.pair:
                cmd_pair(args)
        elif args.command == 'riff':
            if args.play:
                cmd_riff_play(args)
            elif args.add:
                cmd_riff_add(args)
            elif args.list:
                cmd_riff_list(args)
            elif args.stats:
                cmd_riff_stats(args)
        elif args.command == 'add-song':
            args.add_song = args.name
            cmd_add_song(args)
        elif args.command == 'report':
            cmd_report(args)
        elif args.command == 'stats':
            cmd_stats(args)
        elif args.command == 'songs':
            cmd_songs(args)
    except KeyboardInterrupt:
        print("\n\n  Stopped.")


if __name__ == '__main__':
    main()
