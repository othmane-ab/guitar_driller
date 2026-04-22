"""Import songs and riffs from songs.csv into progress.json."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from tuning import note_at
from data.progress import add_song, add_riff


def _riff_notes(string_fret_pairs):
    """Convert [(string, fret), ...] to riff note dicts."""
    return [
        {'note': note_at(s, f), 'string': s, 'fret': f}
        for s, f in string_fret_pairs
    ]


def main():
    # ── Songs with chord pairs ────────────────────────────────────────────────

    add_song('Zina', [
        ('G', 'Cadd9'), ('Cadd9', 'Em7'), ('Em7', 'Dsus4'), ('Dsus4', 'G'),
    ])
    print("Added: Zina")

    add_song('Riptide', [
        ('Am', 'G'), ('G', 'C'),
    ])
    print("Added: Riptide")

    add_song('Ring of Fire', [
        ('G', 'C'), ('G', 'D'), ('D', 'C'),
    ])
    print("Added: Ring of Fire")

    add_song('Jingle Bells', [
        ('C', 'F'), ('C', 'G'), ('F', 'G'), ('C', 'D'),
    ])
    print("Added: Jingle Bells")

    add_song('Sunshine Of Your Love', [])
    print("Added: Sunshine Of Your Love (no pairs)")

    # ── Riffs ─────────────────────────────────────────────────────────────────

    # Twinkle Twinkle — high e string (string 1)
    # "Twinkle twinkle little star" phrase: frets 0-0-7-7-9-9-7
    twinkle_notes = _riff_notes([
        (1, 0), (1, 0), (1, 7), (1, 7), (1, 9), (1, 9), (1, 7),
    ])
    add_riff('Twinkle Twinkle intro', twinkle_notes, song_name='Twinkle Twinkle')
    print("Added riff: Twinkle Twinkle intro")

    # Smoke on the Water — D string (string 4)
    # Two phrases joined: 0-3-5 | 0-3-6-5 (classic riff)
    smoke_notes = _riff_notes([
        (4, 0), (4, 3), (4, 5),
        (4, 0), (4, 3), (4, 6), (4, 5),
    ])
    add_riff('Smoke on the Water', smoke_notes, song_name='Smoke on the Water')
    print("Added riff: Smoke on the Water")

    # Another One Bites the Dust — A string (string 5)
    # 0-0-0-3-0-5 pause 5-3-0
    aobtd_notes = _riff_notes([
        (5, 0), (5, 0), (5, 0), (5, 3), (5, 0), (5, 5), (5, 5), (5, 3), (5, 0),
    ])
    add_riff('Another One Bites the Dust', aobtd_notes, song_name='Another One Bites the Dust')
    print("Added riff: Another One Bites the Dust")

    # TNT by AC/DC — low E string (string 6)
    # 0-3-5-3-5-3
    tnt_notes = _riff_notes([
        (6, 0), (6, 3), (6, 5), (6, 3), (6, 5), (6, 3),
    ])
    add_riff('TNT', tnt_notes, song_name='TNT')
    print("Added riff: TNT")

    # E Minor Pentatonic ascending — multi-string
    # E2(6:0), G2(6:3), A2(5:0), B2(5:2), D3(4:0), E3(4:2), G3(3:0), A3(3:2)
    pentatonic_notes = _riff_notes([
        (6, 0), (6, 3),
        (5, 0), (5, 2),
        (4, 0), (4, 2),
        (3, 0), (3, 2),
    ])
    add_riff('E Minor Pentatonic', pentatonic_notes)
    print("Added riff: E Minor Pentatonic")

    print("\nDone.")


if __name__ == '__main__':
    main()
