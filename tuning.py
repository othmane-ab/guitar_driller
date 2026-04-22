NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

# String number → (note_name, octave), string 1 = high e, string 6 = low E
OPEN_STRINGS = {
    1: ('E', 4),
    2: ('B', 3),
    3: ('G', 3),
    4: ('D', 3),
    5: ('A', 2),
    6: ('E', 2),
}

STRING_LABELS = {1: 'e', 2: 'B', 3: 'G', 4: 'D', 5: 'A', 6: 'E'}


def note_at(string: int, fret: int) -> str:
    name, octave = OPEN_STRINGS[string]
    midi = (octave + 1) * 12 + NOTE_NAMES.index(name) + fret
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_name(note: str) -> str:
    """Strip octave: 'A2' → 'A', 'C#3' → 'C#'"""
    return note[:-1] if note[-1].isdigit() else note


FRET_TABLE: dict[tuple[int, int], str] = {
    (s, f): note_at(s, f)
    for s in range(1, 7)
    for f in range(25)
}
