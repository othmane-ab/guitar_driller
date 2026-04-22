import curses
from drills.base import Target, Result
from tuning import STRING_LABELS


def _tab_lines(target: Target) -> list[str]:
    lines = []
    for s in range(1, 7):
        label = STRING_LABELS[s]
        if s == target.string:
            fret_str = str(target.fret) if target.fret is not None else "-"
            cell = fret_str.center(3, "-")
            marker = " ◄"
        else:
            cell = "---"
            marker = ""
        lines.append(f"  {label} |{cell}|{marker}")
    return lines


def render(stdscr, target: Target, result: Result | None, stats: dict):
    stdscr.erase()
    h, w = stdscr.getmaxyx()
    row = 0

    def put(text, attr=0):
        nonlocal row
        if row < h - 1:
            stdscr.addstr(row, 0, text[:w - 1], attr)
            row += 1

    put("  Guitar Drill", curses.A_BOLD)
    put("")

    # target note
    note_display = f"  Play:  {target.note}  (string {target.string}, fret {target.fret})"
    put(note_display, curses.A_BOLD)
    put("")

    # tab
    for line in _tab_lines(target):
        put(line)
    put("")

    # result feedback
    if result:
        if result.correct:
            streak_str = f"  🔥 x{result.streak}" if result.streak > 1 else ""
            put(f"  ✓  {result.got}  —  {result.reaction_ms:.0f} ms  +{result.score}{streak_str}", curses.A_BOLD)
        else:
            put(f"  ✗  got {result.got}, expected {result.expected}", curses.A_BOLD)
        put("")

    # stats
    if stats.get("total", 0) > 0:
        acc = stats["accuracy"] * 100
        avg = stats["avg_reaction_ms"]
        score = stats.get("total_score", 0)
        streak = stats.get("streak", 0)
        put(f"  score {score}  |  {stats['correct']}/{stats['total']}  acc {acc:.0f}%  avg {avg:.0f} ms  streak {streak}")
        put("")

    put("  q = quit", curses.A_DIM)
    stdscr.refresh()
