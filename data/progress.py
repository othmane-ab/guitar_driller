"""
Persistent progress storage for chord change and riff drills.

Schema:
{
  "pairs": {
    "C-G": [
      {"date": "2026-04-21", "cpm": 14, "avg_conf": 0.82, "duration_s": 60},
      ...
    ]
  },
  "riffs": {
    "Smoke on the Water intro": [
      {
        "date": "2026-04-21",
        "accuracy": 0.83,
        "avg_transition_ms": 680,
        "transitions": {"G3-Bb3": 400, "Bb3-C4": 1200, "C4-G3": 500}
      },
      ...
    ]
  },
  "songs": {
    "Wonderwall": {
      "pairs": [["Em", "G"], ["G", "D"], ["Em", "C"]],
      "riffs": ["Wonderwall intro"]
    }
  }
}
"""

import json
import os
from datetime import date
from statistics import median

from drills.chord_change_drill import pair_key, parse_chord, CPM_WEAK, CPM_STRONG

PROGRESS_FILE = os.path.join(os.path.dirname(__file__), 'progress.json')
HISTORY_WINDOW = 5   # sessions used for median CPM


def _load() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {'pairs': {}, 'riffs': {}, 'notes': {}, 'songs': {}}


def _save(data: dict):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, indent=2)


def record_session(chord_a: str, chord_b: str, cpm: int, avg_conf: float, duration_s: int,
                   detected_changes: int | None = None,
                   reported_changes: int | None = None,
                   recording: str | None = None):
    """
    detected_changes: count from the detector.
    reported_changes: count the user entered (None if they accepted the detected count).
    recording: WAV filename (basename only) for later debugging.
    cpm is always computed from reported_changes when provided, detected otherwise.
    """
    data = _load()
    key = pair_key(chord_a, chord_b)
    entry: dict = {
        'date': str(date.today()),
        'cpm': cpm,
        'avg_conf': round(avg_conf, 3),
        'duration_s': duration_s,
    }
    if detected_changes is not None:
        entry['detected_changes'] = detected_changes
    if reported_changes is not None:
        entry['reported_changes'] = reported_changes
    if recording:
        entry['recording'] = recording
    data['pairs'].setdefault(key, []).append(entry)
    _save(data)


def pair_done_today(chord_a: str, chord_b: str) -> bool:
    """True if this pair already has a session recorded today."""
    data = _load()
    key = pair_key(chord_a, chord_b)
    today = str(date.today())
    return any(s['date'] == today for s in data['pairs'].get(key, []))


def pair_detection_rate(chord_a: str, chord_b: str) -> float | None:
    """
    Average ratio of detected / reported changes over sessions where both were recorded.
    < 1.0 means the detector is under-counting. None if no comparison data yet.
    """
    data = _load()
    key = pair_key(chord_a, chord_b)
    history = data['pairs'].get(key, [])
    rates = [
        s['detected_changes'] / s['reported_changes']
        for s in history
        if s.get('reported_changes') and s.get('detected_changes') is not None
    ]
    return round(sum(rates) / len(rates), 2) if rates else None


def add_song(name: str, pairs: list[tuple[str, str]]):
    data = _load()
    canonical = [[parse_chord(a), parse_chord(b)] for a, b in pairs]
    data['songs'][name] = {'pairs': canonical}
    _save(data)


def get_songs() -> dict:
    return _load().get('songs', {})


def pair_median_cpm(chord_a: str, chord_b: str) -> float | None:
    """Median CPM over last HISTORY_WINDOW sessions, or None if no history."""
    data = _load()
    key = pair_key(chord_a, chord_b)
    history = data['pairs'].get(key, [])
    if not history:
        return None
    recent = history[-HISTORY_WINDOW:]
    return median(s['cpm'] for s in recent)


def pair_trend(chord_a: str, chord_b: str) -> float:
    """
    Positive = improving. Computed as:
    median(last 2 sessions) - median(3 sessions before that).
    Returns 0 if insufficient history.
    """
    data = _load()
    key = pair_key(chord_a, chord_b)
    history = data['pairs'].get(key, [])
    if len(history) < 3:
        return 0.0
    recent = [s['cpm'] for s in history[-2:]]
    older  = [s['cpm'] for s in history[-5:-2]]
    if not older:
        return 0.0
    return median(recent) - median(older)


def classify_pair(chord_a: str, chord_b: str) -> str:
    """Returns 'weak', 'medium', or 'strong'."""
    cpm = pair_median_cpm(chord_a, chord_b)
    if cpm is None:
        return 'weak'
    if cpm < CPM_WEAK:
        return 'weak'
    if cpm < CPM_STRONG:
        return 'medium'
    return 'strong'


def drill_duration(chord_a: str, chord_b: str) -> int:
    """Returns drill duration in seconds based on pair strength."""
    c = classify_pair(chord_a, chord_b)
    return {'weak': 60, 'medium': 45, 'strong': 30}[c]


def song_pairs_ranked(song_name: str) -> list[tuple[str, str]]:
    """Return song pairs sorted weakest first."""
    songs = get_songs()
    if song_name not in songs:
        raise ValueError(f"Song '{song_name}' not found.")
    pairs = [tuple(p) for p in songs[song_name]['pairs']]
    return _rank_pairs(pairs)


def all_pairs_ranked() -> list[tuple[str, str]]:
    """All known pairs across all songs, sorted weakest first."""
    data = _load()
    seen = set()
    pairs = []
    for song in data.get('songs', {}).values():
        for p in song['pairs']:
            key = pair_key(p[0], p[1])
            if key not in seen:
                seen.add(key)
                pairs.append(tuple(p))
    return _rank_pairs(pairs)


def _rank_pairs(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    def sort_key(p):
        cpm = pair_median_cpm(p[0], p[1])
        trend = pair_trend(p[0], p[1])
        if cpm is None:
            return (0, 0.0)          # unseen pairs first
        return (cpm - trend * 0.5,)  # penalise stagnant, reward improving
    return sorted(pairs, key=sort_key)


# ── Note functions ────────────────────────────────────────────────────────────

def record_note_session(results: list[dict]):
    """
    results = [{"note": "F#3", "correct": True, "reaction_ms": 800}, ...]
    Aggregates by note and appends one entry per note per session date.
    """
    data = _load()
    today = str(date.today())
    by_note: dict[str, list] = {}
    for r in results:
        by_note.setdefault(r['note'], []).append(r)

    for note, entries in by_note.items():
        attempts = len(entries)
        correct = sum(1 for e in entries if e['correct'])
        reaction_times = [e['reaction_ms'] for e in entries if e['correct']]
        avg_reaction = round(sum(reaction_times) / len(reaction_times)) if reaction_times else None
        data.setdefault('notes', {}).setdefault(note, []).append({
            'date': today,
            'attempts': attempts,
            'correct': correct,
            'accuracy': round(correct / attempts, 3),
            'avg_reaction_ms': avg_reaction,
        })
    _save(data)


def note_median_accuracy(note: str) -> float | None:
    history = _load().get('notes', {}).get(note, [])
    if not history:
        return None
    recent = history[-HISTORY_WINDOW:]
    return median(s['accuracy'] for s in recent)


def note_avg_reaction(note: str) -> float | None:
    history = _load().get('notes', {}).get(note, [])
    valid = [s['avg_reaction_ms'] for s in history[-HISTORY_WINDOW:] if s['avg_reaction_ms']]
    return median(valid) if valid else None


def weak_notes(top_n: int = 10) -> list[dict]:
    """Return the weakest notes sorted by median accuracy ascending."""
    data = _load()
    rows = []
    for note, history in data.get('notes', {}).items():
        if not history:
            continue
        acc = note_median_accuracy(note)
        reaction = note_avg_reaction(note)
        rows.append({'note': note, 'accuracy': acc or 0.0, 'avg_reaction_ms': reaction})
    rows.sort(key=lambda r: r['accuracy'])
    return rows[:top_n]


def note_stats_table() -> list[dict]:
    data = _load()
    rows = []
    for note, history in data.get('notes', {}).items():
        if not history:
            continue
        latest = history[-1]
        rows.append({
            'note': note,
            'sessions': len(history),
            'median_accuracy': note_median_accuracy(note),
            'last_accuracy': latest['accuracy'],
            'avg_reaction_ms': note_avg_reaction(note),
            'last_date': latest['date'],
        })
    rows.sort(key=lambda r: r['median_accuracy'] or 0)
    return rows


# ── Riff functions ────────────────────────────────────────────────────────────

def add_riff(riff_name: str, notes: list[dict], song_name: str | None = None):
    """
    Register a riff. notes = [{"note": "G3", "string": 4, "fret": 5}, ...]
    Optionally link it to a song.
    """
    data = _load()
    data.setdefault('riff_defs', {})[riff_name] = {'notes': notes}
    if song_name:
        data['songs'].setdefault(song_name, {'pairs': [], 'riffs': []})
        if riff_name not in data['songs'][song_name].get('riffs', []):
            data['songs'][song_name].setdefault('riffs', []).append(riff_name)
    _save(data)


def get_riff(riff_name: str) -> list[dict] | None:
    data = _load()
    riff = data.get('riff_defs', {}).get(riff_name)
    return riff['notes'] if riff else None


def get_riffs() -> dict:
    return _load().get('riff_defs', {})


def record_riff_session(riff_name: str, accuracy: float,
                        avg_transition_ms: float | None,
                        transitions: dict[str, float],
                        recording: str | None = None):
    data = _load()
    entry: dict = {
        'date': str(date.today()),
        'accuracy': round(accuracy, 3),
        'avg_transition_ms': round(avg_transition_ms) if avg_transition_ms else None,
        'transitions': {k: round(v) for k, v in transitions.items()},
    }
    if recording:
        entry['recording'] = recording
    data.setdefault('riffs', {}).setdefault(riff_name, []).append(entry)
    _save(data)


def riff_history(riff_name: str) -> list[dict]:
    return _load().get('riffs', {}).get(riff_name, [])


def riff_median_accuracy(riff_name: str) -> float | None:
    history = riff_history(riff_name)
    if not history:
        return None
    recent = history[-HISTORY_WINDOW:]
    return median(s['accuracy'] for s in recent)


def riff_weak_transitions(riff_name: str) -> list[tuple[str, float]]:
    """Return transitions sorted slowest first, based on last session."""
    history = riff_history(riff_name)
    if not history:
        return []
    last = history[-1].get('transitions', {})
    return sorted(last.items(), key=lambda x: -x[1])


def song_riffs(song_name: str) -> list[str]:
    songs = get_songs()
    if song_name not in songs:
        return []
    return songs[song_name].get('riffs', [])


def riff_stats_table() -> list[dict]:
    data = _load()
    rows = []
    for name, history in data.get('riffs', {}).items():
        if not history:
            continue
        latest = history[-1]
        median_acc = riff_median_accuracy(name)
        weak = riff_weak_transitions(name)
        rows.append({
            'riff': name,
            'sessions': len(history),
            'median_accuracy': f"{median_acc:.0%}" if median_acc else '-',
            'last_accuracy': f"{latest['accuracy']:.0%}",
            'avg_transition_ms': latest.get('avg_transition_ms'),
            'slowest_transition': weak[0] if weak else None,
            'last_date': latest['date'],
        })
    rows.sort(key=lambda r: r['median_accuracy'])
    return rows


def stats_table() -> list[dict]:
    """All pairs with their latest stats, sorted weakest first."""
    data = _load()
    rows = []
    for key, history in data['pairs'].items():
        if not history:
            continue
        parts = key.split('-')
        if len(parts) != 2:
            continue
        a, b = parts
        cpm = pair_median_cpm(a, b)
        trend = pair_trend(a, b)
        latest = history[-1]
        rows.append({
            'pair': f"{a} ↔ {b}",
            'median_cpm': round(cpm, 1) if cpm else 0,
            'trend': round(trend, 1),
            'last_cpm': latest['cpm'],
            'last_conf': f"{latest['avg_conf']:.0%}",
            'last_date': latest['date'],
            'strength': classify_pair(a, b),
            'sessions': len(history),
        })
    rows.sort(key=lambda r: r['median_cpm'])
    return rows
