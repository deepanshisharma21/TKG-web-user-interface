"""Data models for the Temporal Knowledge Graph."""
import datetime as dt
from dataclasses import dataclass, field


@dataclass
class Person:
    """A stable made-up ID that follows one person across meetings."""
    person_id: str                     # e.g. "Person_017"
    group: str | None = None           # department name
    name: str | None = None            # real/spoken name, if the transcript has one
    confidence: float = 1.0


@dataclass
class Utterance:
    """One spoken line."""
    meeting_id: str
    index: int
    speaker_label: str                 # "Speaker1" - restarts every meeting
    text: str
    date: dt.date
    start_sec: float | None = None     # seconds from the start of the recording
    person_id: str | None = None       # filled in later by identity.py


@dataclass
class Meeting:
    meeting_id: str
    date: dt.date
    department: str
    candidate_id: str | None = None
    panel: dict[str, str] = field(default_factory=dict)        # {"Speaker1": "Person_001"}
    names: dict[str, str] = field(default_factory=dict)        # {"Person_001": "Priya"}
    utterances: list[Utterance] = field(default_factory=list)


@dataclass
class StatusFact:
    """A status that was true for a window of time. Old facts are never deleted:
    valid_to is filled in and the new fact points back to the one it replaces."""
    subject_id: str
    status: str
    valid_from: dt.date
    valid_to: dt.date | None = None
    source_meeting_id: str | None = None
    replaces: str | None = None
