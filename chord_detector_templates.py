import argparse
import threading
import numpy as np
import sounddevice as sd
import librosa

SAMPLE_RATE = 22050
BLOCK_SIZE = 2048           # ~93ms per callback
WINDOW_SECONDS = 0.8        # analysis window
WINDOW_SIZE = int(SAMPLE_RATE * WINDOW_SECONDS)
RMS_THRESHOLD = 0.001
CONFIDENCE_THRESHOLD = 0.75

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
NOTE_INDEX = {n: i for i, n in enumerate(NOTE_NAMES)}
NOTE_INDEX.update({'Db': 1, 'Eb': 3, 'Gb': 6, 'Ab': 8, 'Bb': 10})

# intervals from root: (semitones)
CHORD_INTERVALS = {
    '':     [0, 4, 7],        # major
    'm':    [0, 3, 7],        # minor
    '7':    [0, 4, 7, 10],    # dominant 7th
    'maj7': [0, 4, 7, 11],    # major 7th
    'm7':   [0, 3, 7, 10],    # minor 7th
    'sus2': [0, 2, 7],        # suspended 2nd
    'sus4': [0, 5, 7],        # suspended 4th
    '5':    [0, 7],           # power chord
    'dim':  [0, 3, 6],        # diminished
    'aug':  [0, 4, 8],        # augmented
    'add9': [0, 2, 4, 7],     # add9
}

def _build_template(root, intervals):
    t = np.zeros(12)
    for i in intervals:
        t[(root + i) % 12] = 1.0
    return t / np.linalg.norm(t)

ALL_TEMPLATES = {
    (NOTE_NAMES[r] if q == '' else f"{NOTE_NAMES[r]}{q}"): _build_template(r, iv)
    for r in range(12)
    for q, iv in CHORD_INTERVALS.items()
}

CHORD_TYPES = ', '.join(
    f"{'C' if q == '' else f'C{q}'}" for q in CHORD_INTERVALS
)


def parse_chord(name):
    for note in sorted(NOTE_INDEX, key=len, reverse=True):
        if name.startswith(note):
            quality = name[len(note):]
            if quality in CHORD_INTERVALS:
                root = NOTE_INDEX[note]
                canonical = NOTE_NAMES[root] if quality == '' else f"{NOTE_NAMES[root]}{quality}"
                return canonical
    raise ValueError(
        f"Unknown chord: '{name}'\n"
        f"Supported types (any root): {CHORD_TYPES}"
    )


def detect_chord(audio, chord_set=None):
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < RMS_THRESHOLD:
        return None, 0.0

    chroma = librosa.feature.chroma_cqt(y=audio, sr=SAMPLE_RATE)
    vec = chroma.mean(axis=1)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return None, 0.0
    vec /= norm

    pool = chord_set if chord_set else ALL_TEMPLATES
    best, best_score = None, -1.0
    for name in pool:
        score = float(np.dot(vec, ALL_TEMPLATES[name]))
        if score > best_score:
            best, best_score = name, score

    return best, best_score


_new_chunk = None
_lock = threading.Lock()
_event = threading.Event()


def _callback(indata, *_):
    global _new_chunk
    with _lock:
        _new_chunk = indata[:, 0].astype(np.float32).copy()
    _event.set()


def main():
    parser = argparse.ArgumentParser(description='Guitar Chord Detector — template matching')
    parser.add_argument(
        '--chords', nargs='+', metavar='CHORD',
        help='restrict to specific chords, e.g. --chords G C Am D'
    )
    args = parser.parse_args()

    chord_set = None
    if args.chords:
        chord_set = {}
        for c in args.chords:
            canonical = parse_chord(c)
            chord_set[canonical] = ALL_TEMPLATES[canonical]
        print(f"Chord set: {', '.join(chord_set)}")
    else:
        print(f"Detecting all chords ({len(ALL_TEMPLATES)} templates)")

    print("Strum and hold a chord. Ctrl+C to stop.\n")

    buf = np.zeros(WINDOW_SIZE, dtype=np.float32)
    last_chord = None

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE, channels=1, callback=_callback):
            while True:
                _event.wait()
                _event.clear()
                with _lock:
                    chunk = _new_chunk.copy()

                buf = np.roll(buf, -len(chunk))
                buf[-len(chunk):] = chunk

                chord, conf = detect_chord(buf, chord_set)

                if chord and conf >= CONFIDENCE_THRESHOLD and chord != last_chord:
                    print(f"  {chord:<6}  conf: {conf:.0%}")
                    last_chord = chord
                elif chord is None:
                    last_chord = None

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == '__main__':
    main()
