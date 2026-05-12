import time
from dataclasses import dataclass, field
from detector import NoteDetector


@dataclass
class RiffNote:
    note: str        # e.g. "G3"
    string: int      # 1-6 (display only)
    fret: int        # 0-24 (display only)


@dataclass
class NoteResult:
    target: str
    got: str | None
    correct: bool
    transition_ms: float | None  # None for the first note


@dataclass
class RiffResult:
    note_results: list[NoteResult] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if not self.note_results:
            return 0.0
        return sum(1 for r in self.note_results if r.correct) / len(self.note_results)

    @property
    def avg_transition_ms(self) -> float | None:
        transitions = [r.transition_ms for r in self.note_results if r.transition_ms is not None]
        if not transitions:
            return None
        return sum(transitions) / len(transitions)

    @property
    def transitions(self) -> dict[str, float]:
        result = {}
        for i, r in enumerate(self.note_results):
            if i == 0 or r.transition_ms is None:
                continue
            prev = self.note_results[i - 1].target
            key = f"{prev}-{r.target}"
            result[key] = round(r.transition_ms)
        return result


class RiffDrill:
    """
    Plays through a riff note by note, tracking accuracy and transition times.
    Uses NoteDetector (pyin-based) for pitch detection.
    """

    def __init__(self, notes: list[RiffNote], timeout_per_note: float = 5.0):
        self.notes = notes
        self.timeout_per_note = timeout_per_note

    def run(self, on_note_result=None, stream_factory=None) -> RiffResult:
        """
        on_note_result(index, result, next_note) — called after each note attempt.
        stream_factory: optional callable(callback) → context manager, for testing.
        Returns RiffResult.
        """
        result = RiffResult()
        detector = NoteDetector()
        detector.start(stream_factory=stream_factory)

        last_detected_time: float | None = None

        try:
            for i, riff_note in enumerate(self.notes):
                detector.flush()
                next_note = self.notes[i + 1] if i + 1 < len(self.notes) else None
                deadline = time.monotonic() + self.timeout_per_note
                got = None
                got_time = None

                while time.monotonic() < deadline:
                    detection = detector.get(timeout=0.05)
                    if detection:
                        note, confidence, ts = detection
                        got = note
                        got_time = ts
                        break

                correct = (got == riff_note.note) if got else False
                transition_ms = None
                if last_detected_time is not None and got_time is not None:
                    transition_ms = (got_time - last_detected_time) * 1000

                note_result = NoteResult(
                    target=riff_note.note,
                    got=got,
                    correct=correct,
                    transition_ms=transition_ms,
                )
                result.note_results.append(note_result)

                if got_time:
                    last_detected_time = got_time

                if on_note_result:
                    on_note_result(i, note_result, next_note)

        finally:
            detector.stop()

        return result
