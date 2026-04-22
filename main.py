import argparse
import curses
import time

from detector import NoteDetector
from drills.fret_trainer import FretTrainer
import ui


def parse_args():
    parser = argparse.ArgumentParser(description="Guitar Drill")
    parser.add_argument(
        "--strings", nargs="+", type=int, default=list(range(1, 7)),
        metavar="N", help="strings to include 1-6 (1=high e, 6=low E). default: all"
    )
    parser.add_argument(
        "--frets", nargs=2, type=int, default=[0, 12],
        metavar=("MIN", "MAX"), help="fret range. default: 0 12"
    )
    args = parser.parse_args()
    #for example, --strings 1 2 3 --frets 3 5

    invalid = [s for s in args.strings if s not in range(1, 7)]
    if invalid:
        parser.error(f"invalid strings: {invalid}. must be 1-6")
    if args.frets[0] > args.frets[1] or not (0 <= args.frets[0] <= 24) or not (0 <= args.frets[1] <= 24):
        parser.error("frets must be two values between 0-24, min <= max")

    return args


def run(stdscr, args):
    curses.curs_set(0)
    stdscr.nodelay(True)

    detector = NoteDetector()
    drill = FretTrainer(strings=args.strings, fret_range=tuple(args.frets))
    detector.start()

    target = drill.next_target()
    result = None
    show_result_until = 0.0

    try:
        while True:
            now = time.monotonic()

            # clear result after 1.5s and advance to next target
            if result and now >= show_result_until:
                target = drill.next_target()
                result = None

            ui.render(stdscr, target, result, drill.stats())

            # quit
            key = stdscr.getch()
            if key == ord('q'):
                break

            # only listen for new notes when not showing a result
            if result is None:
                detection = detector.get(timeout=0.05)
                if detection:
                    note, confidence, timestamp = detection
                    result = drill.check(note, timestamp)
                    detector.flush()  # require silence before next detection
                    show_result_until = time.monotonic() + 1.5
    finally:
        detector.stop()


if __name__ == "__main__":
    args = parse_args()
    curses.wrapper(run, args)
