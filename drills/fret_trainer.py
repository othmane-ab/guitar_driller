import random
import time

from .base import Target, Result, BeatEvent
from tuning import FRET_TABLE, note_name


class FretTrainer:
    """Show a random fret position, player must play the correct note."""

    def __init__(self, strings: list[int] | None = None, fret_range: tuple[int, int] = (0, 12)):
        self.strings = strings or list(range(1, 7))
        self.fret_range = fret_range
        self._target: Target | None = None
        self._shown_at: float = 0.0
        self._history: list[Result] = []
        self._streak: int = 0
        self._total_score: int = 0

    def next_target(self) -> Target:
        string = random.choice(self.strings)
        fret = random.randint(*self.fret_range)
        note = FRET_TABLE[(string, fret)]
        self._target = Target(note=note, string=string, fret=fret)
        self._shown_at = time.monotonic()
        return self._target

    def check(self, note: str, timestamp: float) -> Result:
        assert self._target is not None
        reaction_ms = (timestamp - self._shown_at) * 1000
        correct = note_name(note) == note_name(self._target.note)

        if correct:
            self._streak += 1
            multiplier = 1.0 + (self._streak - 1) * 0.5  # x1, x1.5, x2 ...
            speed_bonus = max(0, 500 - int(reaction_ms))
            score = int((100 + speed_bonus) * multiplier)
        else:
            self._streak = 0
            score = 0

        self._total_score += score
        result = Result(
            correct=correct,
            expected=self._target.note,
            got=note,
            reaction_ms=reaction_ms,
            score=score,
            streak=self._streak,
        )
        self._history.append(result)
        return result

    def stats(self) -> dict:
        if not self._history:
            return {"total": 0, "correct": 0, "accuracy": 0.0, "avg_reaction_ms": 0.0}
        correct = [r for r in self._history if r.correct]
        return {
            "total": len(self._history),
            "correct": len(correct),
            "accuracy": len(correct) / len(self._history),
            "avg_reaction_ms": sum(r.reaction_ms for r in correct) / len(correct) if correct else 0.0,
            "total_score": self._total_score,
            "streak": self._streak,
        }

    def tick(self) -> BeatEvent | None:
        return None
