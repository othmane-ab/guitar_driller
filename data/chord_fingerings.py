"""
Chord fingering data and ASCII diagram rendering.

shape:   6 ints, strings low-E → high-e.  -1 = muted, 0 = open, 1+ = fret number.
fingers: 6 ints, matching shape.          0 = open/muted, 1-4 = index→pinky.
barre:   (fret, finger) or None.
"""

FINGERINGS: dict[str, dict] = {
    # ── Open major ────────────────────────────────────────────────────────────
    'A':     {'shape': [-1, 0, 2, 2, 2,  0], 'fingers': [0, 0, 1, 2, 3, 0]},
    'C':     {'shape': [-1, 3, 2, 0, 1,  0], 'fingers': [0, 3, 2, 0, 1, 0]},
    'D':     {'shape': [-1,-1, 0, 2, 3,  2], 'fingers': [0, 0, 0, 1, 3, 2]},
    'E':     {'shape': [ 0, 2, 2, 1, 0,  0], 'fingers': [0, 2, 3, 1, 0, 0]},
    'F':     {'shape': [ 1, 1, 2, 3, 3,  1], 'fingers': [1, 1, 2, 3, 4, 1],
              'barre': (1, 1)},
    'G':     {'shape': [ 3, 2, 0, 0, 0,  3], 'fingers': [2, 1, 0, 0, 0, 4]},

    # ── Open minor ────────────────────────────────────────────────────────────
    'Am':    {'shape': [-1, 0, 2, 2, 1,  0], 'fingers': [0, 0, 2, 3, 1, 0]},
    'Dm':    {'shape': [-1,-1, 0, 2, 3,  1], 'fingers': [0, 0, 0, 2, 3, 1]},
    'Em':    {'shape': [ 0, 2, 2, 0, 0,  0], 'fingers': [0, 2, 3, 0, 0, 0]},

    # ── Common variants ───────────────────────────────────────────────────────
    'Cadd9': {'shape': [-1, 3, 2, 0, 3,  0], 'fingers': [0, 3, 2, 0, 4, 0]},
    'Cmaj7': {'shape': [-1, 3, 2, 0, 0,  0], 'fingers': [0, 3, 2, 0, 0, 0]},
    'Dsus4': {'shape': [-1,-1, 0, 2, 3,  3], 'fingers': [0, 0, 0, 1, 3, 4]},
    'Em7':   {'shape': [ 0, 2, 2, 0, 3,  3], 'fingers': [0, 1, 2, 0, 3, 4]},
    'Fmaj7': {'shape': [-1,-1, 3, 2, 1,  0], 'fingers': [0, 0, 3, 2, 1, 0]},

    # ── Power chords ──────────────────────────────────────────────────────────
    'A5':    {'shape': [-1, 0, 2, 2, -1,-1], 'fingers': [0, 0, 1, 2, 0, 0]},
    'E5':    {'shape': [ 0, 2, 2,-1, -1,-1], 'fingers': [0, 1, 2, 0, 0, 0]},
    'G5':    {'shape': [ 3, 5, 5,-1, -1,-1], 'fingers': [1, 3, 4, 0, 0, 0]},
}

_STRING_NAMES = ['E', 'A', 'D', 'G', 'B', 'e']   # low → high
_FINGER_NAMES = {1: '①', 2: '②', 3: '③', 4: '④'}


def chord_diagram_lines(chord_name: str) -> list[str]:
    """
    Return a list of text lines for an ASCII chord diagram.
    Returns an empty list if the chord has no fingering data.

    Example output for 'Am':
        Am
        e ─0──
        B ─1──①
        G ─2──②
        D ─2──③
        A ─0──
        E ─×──
    """
    info = FINGERINGS.get(chord_name)
    if not info:
        return []

    shape   = info['shape']
    fingers = info['fingers']
    barre   = info.get('barre')

    lines = [chord_name]
    # Display high-e first (index 5 down to 0)
    for i in range(5, -1, -1):
        name = _STRING_NAMES[i]
        fret = shape[i]
        finger = fingers[i]

        if fret == -1:
            fret_str = '×'
        elif fret == 0:
            fret_str = '0'
        else:
            fret_str = str(fret)

        finger_str = _FINGER_NAMES.get(finger, '')
        if barre and finger == barre[1] and fret == barre[0]:
            finger_str = f'{finger_str}barre'

        lines.append(f'  {name} ─{fret_str}── {finger_str}')

    return lines


def format_pair(chord_a: str, chord_b: str, col_width: int = 22) -> str:
    """
    Return a side-by-side ASCII diagram for two chords as a single string.
    Falls back gracefully for unknown chords.
    """
    left  = chord_diagram_lines(chord_a)
    right = chord_diagram_lines(chord_b)

    if not left and not right:
        return ''

    # Pad shorter column
    height = max(len(left), len(right))
    left  += [''] * (height - len(left))
    right += [''] * (height - len(right))

    lines = []
    for l, r in zip(left, right):
        lines.append(f'{l:<{col_width}}{r}')
    return '\n'.join(lines)
