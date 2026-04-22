from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Target:
    note: str                       # expected note name+octave e.g. 'A2'
    string: int | None = None       # 1-6
    fret: int | None = None         # 0-24
    sequence: list[str] = field(default_factory=list)  # for sequence drills


@dataclass
class Result:
    correct: bool
    expected: str
    got: str
    reaction_ms: float
    timing_error_ms: float = 0.0
    score: int = 0
    streak: int = 0    # for rhythm drills


@dataclass
class BeatEvent:
    bpm: int
    beat: int                       # beat number within measure


@runtime_checkable
class Drill(Protocol):
    def next_target(self) -> Target: ...
    def check(self, note: str, timestamp: float) -> Result: ...
    def stats(self) -> dict: ...
    def tick(self) -> BeatEvent | None: ...
