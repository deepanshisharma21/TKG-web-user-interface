"""Parser: turns transcript text into a Meeting.

Two kinds of text are accepted:
  1. The project format: a header (MEETING / DATE / DEPARTMENT / CANDIDATE / PANEL),
     a line with '---', then 'Speaker1: text' lines.
  2. Anything else: plain 'Name: text' lines, or just text. See parse_loose().
"""
import datetime as dt
import re
from pathlib import Path

from .models import Meeting, Utterance


def parse_transcript(text: str) -> Meeting:
    lines = text.strip().splitlines()

    header: dict[str, str] = {}
    body_start = None
    for i, line in enumerate(lines):
        if line.strip() == "---":
            body_start = i + 1
            break
        if ":" in line:
            key, _, value = line.partition(":")
            header[key.strip().upper()] = value.strip()

    if body_start is None:
        raise ValueError("Transcript has no '---' line between header and speech")
    for required in ("MEETING", "DATE", "DEPARTMENT"):
        if required not in header:
            raise ValueError(f"Transcript header is missing {required}")

    meeting_date = dt.date.fromisoformat(header["DATE"])
    candidate = header.get("CANDIDATE", "").strip()
    candidate_id = None if candidate.lower() in ("", "none") else candidate

    panel: dict[str, str] = {}
    for pair in header.get("PANEL", "").split(","):
        if "=" in pair:
            label, _, person_id = pair.partition("=")
            panel[label.strip()] = person_id.strip()

    meeting = Meeting(meeting_id=header["MEETING"], date=meeting_date,
                      department=header["DEPARTMENT"], candidate_id=candidate_id, panel=panel)

    index = 0
    for line in lines[body_start:]:
        line = line.strip()
        if not line:
            continue
        label, _, speech = line.partition(":")
        if not label.strip().startswith("Speaker"):
            raise ValueError(f"Cannot read this line in {meeting.meeting_id}: {line}")
        meeting.utterances.append(Utterance(
            meeting_id=meeting.meeting_id, index=index, speaker_label=label.strip(),
            text=speech.strip(), date=meeting_date))
        index += 1
    return meeting


_NAME_LINE = re.compile(r"^\s*([A-Za-z][\w .'\-]{0,39}?)\s*:\s*(.+\S)\s*$")


def parse_loose(text: str, meeting_id: str, date: dt.date, department: str = "Uploads",
                unique: str = "U") -> Meeting:
    """Read a transcript that has no header.

    'Priya: hello' lines become speakers (each distinct name is one person).
    Lines with no 'name:' prefix become one speaker, 'Speaker1'.
    """
    meeting = Meeting(meeting_id=meeting_id, date=date, department=department)
    labels: dict[str, str] = {}                    # spoken name -> Speaker label
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        m = _NAME_LINE.match(raw)
        name, speech = (m.group(1).strip(), m.group(2)) if m else (None, raw)
        key = name or "__single__"
        if key not in labels:
            labels[key] = f"Speaker{len(labels) + 1}"
            person_id = f"Person_{unique}_{len(labels)}"
            meeting.panel[labels[key]] = person_id
            if name:
                meeting.names[person_id] = name
        meeting.utterances.append(Utterance(
            meeting_id=meeting_id, index=len(meeting.utterances), speaker_label=labels[key],
            text=speech, date=date))
    if not meeting.utterances:
        raise ValueError("The file has no readable text.")
    return meeting


def load_transcripts(folder: str = "data/transcripts") -> list[Meeting]:
    """Parse every .txt file in the folder, oldest meeting first."""
    meetings = [parse_transcript(p.read_text(encoding="utf-8"))
                for p in sorted(Path(folder).glob("*.txt"))]
    return sorted(meetings, key=lambda m: m.date)


if __name__ == "__main__":
    for m in load_transcripts():
        print(m.date, m.meeting_id, m.department, "candidate =", m.candidate_id,
              "| lines =", len(m.utterances))
