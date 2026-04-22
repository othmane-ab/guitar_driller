import numpy as np
import sounddevice as sd
import librosa

SAMPLE_RATE = 22050
BLOCK_SIZE = 4096  # ~185ms window
SILENCE_THRESHOLD = 0.02

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def freq_to_note(freq):
    if freq <= 0:
        return None, None
    midi = 12 * np.log2(freq / 440.0) + 69
    midi_rounded = round(midi)
    note = NOTE_NAMES[midi_rounded % 12]
    octave = (midi_rounded // 12) - 1
    cents_off = (midi - midi_rounded) * 100
    return f"{note}{octave}", cents_off

FMIN = librosa.note_to_hz('E2')  # ~82 Hz
FMAX = librosa.note_to_hz('E6')  # ~1319 Hz
RMS_THRESHOLD = 0.001
VOICED_RATIO_MIN = 0.2      # at least 30% of frames must be voiced

def detect_note(audio):
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < RMS_THRESHOLD:
        return None, None, None

    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio,
        fmin=FMIN,
        fmax=FMAX,
        sr=SAMPLE_RATE,
    )

    voiced = voiced_flag & ~np.isnan(f0)
    if voiced.sum() / len(voiced) < VOICED_RATIO_MIN:
        return None, None, None

    # median across all voiced frames — robust against harmonic outliers
    freq = np.median(f0[voiced])
    confidence = float(np.mean(voiced_prob[voiced]))

    note, cents = freq_to_note(freq)
    return note, cents, confidence

def callback(indata, *_):
    audio = indata[:, 0].astype(np.float32)
    note, cents, confidence = detect_note(audio)

    if note and confidence >= 0.05:
        tuning = ""
        if abs(cents) > 5:
            tuning = f"  {'sharp' if cents > 0 else 'flat'} {abs(cents):.0f}¢"
        print(f"  {note:<4}  conf: {confidence:.0%}{tuning}")

print("Guitar Note Detector")
print("====================")
print("Play a note on your guitar. Press Ctrl+C to stop.\n")

try:
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        callback=callback,
    ):
        while True:
            sd.sleep(100)
except KeyboardInterrupt:
    print("\nStopped.")
