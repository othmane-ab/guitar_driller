"""One-time import of 1-minute.csv historical data into progress.json."""

import csv
import json
import os
from datetime import datetime

PROGRESS_FILE = os.path.join(os.path.dirname(__file__), 'data', 'progress.json')
CSV_FILE = os.path.expanduser('~/Desktop/1-minute.csv')


def _load():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {'pairs': {}, 'riffs': {}, 'notes': {}, 'songs': {}}


def _save(data):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, indent=2)


def _pair_key(a, b):
    return '-'.join(sorted([a, b]))


def _parse_date(s):
    return datetime.strptime(s.strip(), '%m/%d/%y').strftime('%Y-%m-%d')


def main():
    data = _load()

    with open(CSV_FILE, newline='') as f:
        rows = list(csv.reader(f))

    headers = rows[0]
    date_cols = headers[3:]   # date strings starting at column index 3

    imported = 0
    skipped = 0
    pairs_seen = set()

    for row in rows[1:]:
        if len(row) < 3:
            continue
        chord_a = row[0].strip()
        chord_b = row[1].strip()
        if not chord_a or not chord_b:
            continue

        key = _pair_key(chord_a, chord_b)
        pairs_seen.add(f"{chord_a} ↔ {chord_b}")

        for i, date_str in enumerate(date_cols):
            col = i + 3
            if col >= len(row):
                break
            val = row[col].strip()
            if not val or val in ('#NUM!', '-'):
                continue
            try:
                cpm = int(val)
            except ValueError:
                skipped += 1
                continue
            try:
                date = _parse_date(date_str)
            except ValueError:
                skipped += 1
                continue

            data['pairs'].setdefault(key, []).append({
                'date': date,
                'cpm': cpm,
                'avg_conf': 0.0,   # not tracked in spreadsheet
                'duration_s': 60,
            })
            imported += 1

    # sort each pair's history chronologically
    for key in data['pairs']:
        data['pairs'][key].sort(key=lambda x: x['date'])

    _save(data)

    print(f"Imported {imported} sessions across {len(pairs_seen)} pairs.")
    print(f"Skipped {skipped} invalid cells.\n")
    print("Pairs imported:")
    for p in sorted(pairs_seen):
        print(f"  {p}")


if __name__ == '__main__':
    main()
