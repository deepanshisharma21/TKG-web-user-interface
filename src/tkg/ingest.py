"""Your own recordings: audio/video or transcript file -> a private graph you can question.

    audio / video  -> speech-to-text (faster-whisper) -> lines with times
                      (+ speaker separation if pyannote and HF_TOKEN are set up)
    .txt .md       -> project format (header + '---') or plain 'Name: text' lines or just text
    .srt .vtt      -> subtitle files (times are kept)

Each upload gets its own graph, 'upload_<id>', so it never mixes with the sample meetings
or with anybody else's upload.
"""
import datetime as dt
import os
import re
import uuid
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from .build import load_meetings
from .db import delete_graph, graph_exists
from .models import Meeting, Utterance
from .parser import parse_loose, parse_transcript

load_dotenv()

TEXT_EXTS = {".txt", ".md", ".text"}
SUBTITLE_EXTS = {".srt", ".vtt"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".wma", ".mp4", ".mkv", ".mov", ".webm", ".avi"}
SUPPORTED = sorted(TEXT_EXTS | SUBTITLE_EXTS | AUDIO_EXTS)

_whisper = None


def graph_name_for(upload_id: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{8}", upload_id or ""):
        raise ValueError("Invalid upload id.")
    return f"upload_{upload_id}"


def delete_upload(upload_id: str) -> None:
    delete_graph(graph_name_for(upload_id))


def upload_exists(upload_id: str) -> bool:
    try:
        return graph_exists(graph_name_for(upload_id))
    except ValueError:
        return False


def _slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", Path(name).stem).strip("_")
    return s[:40] or "Recording"


# ---------------- speech to text ----------------

def transcribe(path: str) -> list[tuple[float, float, str]]:
    """[(start, end, text)] using faster-whisper (runs on your computer, no key needed)."""
    global _whisper
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError("Audio needs faster-whisper:  pip install faster-whisper") from error
    if _whisper is None:
        _whisper = WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu", compute_type="int8")
    segments, _info = _whisper.transcribe(path, vad_filter=True)
    return [(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()]


def diarize(path: str) -> list[tuple[float, float, str]] | None:
    """[(start, end, 'SPEAKER_00')] or None when speaker separation is not set up."""
    token = os.getenv("HF_TOKEN")
    if not token:
        return None
    try:
        from pyannote.audio import Pipeline
    except ImportError:
        return None
    name = "pyannote/speaker-diarization-3.1"
    try:
        try:
            pipe = Pipeline.from_pretrained(name, token=token)
        except TypeError:
            pipe = Pipeline.from_pretrained(name, use_auth_token=token)
        result = pipe(path)
        annotation = getattr(result, "speaker_diarization", result)
        return [(t.start, t.end, spk) for t, _, spk in annotation.itertracks(yield_label=True)]
    except Exception:                                        # noqa: BLE001
        return None


def _speaker_at(turns: list[tuple[float, float, str]], start: float, end: float) -> str | None:
    best, best_overlap = None, 0.0
    for s, e, spk in turns:
        overlap = min(e, end) - max(s, start)
        if overlap > best_overlap:
            best, best_overlap = spk, overlap
    return best


def _meeting_from_audio(path: str, meeting_id: str, uid: str, department: str,
                        progress: Callable[[str], None]) -> tuple[Meeting, str]:
    progress("Turning speech into text (the first time this downloads the speech model)...")
    segments = transcribe(path)
    if not segments:
        raise ValueError("No speech was found in this recording.")
    progress("Working out who is speaking...")
    turns = diarize(path)
    meeting = Meeting(meeting_id=meeting_id, date=dt.date.today(), department=department)
    labels: dict[str, str] = {}
    for start, end, text in segments:
        raw = (_speaker_at(turns, start, end) if turns else None) or "single"
        if raw not in labels:
            labels[raw] = f"Speaker{len(labels) + 1}"
            meeting.panel[labels[raw]] = f"Person_{uid}_{len(labels)}"
        meeting.utterances.append(Utterance(meeting_id=meeting_id, index=len(meeting.utterances),
                                            speaker_label=labels[raw], text=text, date=meeting.date,
                                            start_sec=round(start, 1)))
    note = (f"{len(labels)} speaker(s) told apart" if turns
            else "speakers were not told apart (all lines are one speaker)")
    return meeting, note


# ---------------- text files ----------------

_CUE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->")


def _meeting_from_subtitles(text: str, meeting_id: str, uid: str, department: str) -> Meeting:
    meeting = Meeting(meeting_id=meeting_id, date=dt.date.today(), department=department)
    person = f"Person_{uid}_1"
    meeting.panel["Speaker1"] = person
    start = None
    for raw in text.splitlines():
        line = raw.strip()
        cue = _CUE.search(line)
        if cue:
            h, m, s, _ms = cue.groups()
            start = int(h) * 3600 + int(m) * 60 + int(s)
            continue
        if not line or line.isdigit() or line.upper().startswith("WEBVTT"):
            continue
        meeting.utterances.append(Utterance(meeting_id=meeting_id, index=len(meeting.utterances),
                                            speaker_label="Speaker1", text=re.sub(r"<[^>]+>", "", line),
                                            date=meeting.date, start_sec=start))
    return meeting


def _meeting_from_text(text: str, meeting_id: str, uid: str, department: str) -> Meeting:
    if re.search(r"^\s*---\s*$", text, flags=re.MULTILINE) and re.search(r"^\s*MEETING\s*:", text,
                                                                         flags=re.IGNORECASE | re.MULTILINE):
        try:
            return parse_transcript(text)                    # the project's own format
        except ValueError:
            pass
    return parse_loose(text, meeting_id, dt.date.today(), department, unique=uid)


def read_text(path: str) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


# ---------------- main entry ----------------

def ingest_file(path: str, filename: str, department: str = "Uploads",
                progress: Callable[[str], None] = lambda _m: None) -> dict:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"'{ext or filename}' is not supported. Use one of: {', '.join(SUPPORTED)}")

    upload_id = uuid.uuid4().hex[:8]
    meeting_id = _slug(filename)
    note = ""

    if ext in AUDIO_EXTS:
        meeting, note = _meeting_from_audio(path, meeting_id, upload_id, department, progress)
    elif ext in SUBTITLE_EXTS:
        meeting = _meeting_from_subtitles(read_text(path), meeting_id, upload_id, department)
    else:
        meeting = _meeting_from_text(read_text(path), meeting_id, upload_id, department)
    if not meeting.utterances:
        raise ValueError("The file has no readable text.")

    progress("Finding topics and concerns...")
    graph = graph_name_for(upload_id)
    try:
        info = load_meetings([meeting], graph=graph, use_llm=bool(os.getenv("OPENROUTER_API_KEY")))
    except Exception:
        delete_graph(graph)                                  # leave nothing half-built
        raise
    return {"upload_id": upload_id, "meeting_id": meeting.meeting_id, "filename": filename,
            "lines": info["lines"], "speakers": len(meeting.panel), "note": note}
