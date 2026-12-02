"""Extraction: topics, concerns and status from spoken lines.

Two extractors give the SAME output format:
  - keyword_extract_all: free and instant, knows only a few topics (used for the samples)
  - llm_extract_all: asks the LLM, works on any recording (used for uploads),
    and falls back to the keyword version if the LLM is unavailable.
"""
import re

from pydantic import BaseModel, Field

from .models import Meeting
from .tracing import observe

TOPIC_KEYWORDS = {
    "communication": "communication skills",
    "technical": "technical skills",
    "system design": "system design",
}
CONCERN_CUES = [r"\bstruggl", r"\bunclear\b", r"\bconcern", r"\bweak\b", r"\bpoor\b",
                r"\bworr", r"\brisk", r"\bproblem", r"\bissue\b", r"\btoo tight\b"]
STATUS_PATTERNS = [(r"\bon hold\b", "on hold"), (r"\bmove forward\b", "move forward")]


class Extraction(BaseModel):
    """The fixed output format. Anything that does not fit is rejected."""
    topics: list[str] = Field(default_factory=list)
    concerns: list[str] = Field(default_factory=list)     # topics mentioned as a problem
    status: str | None = None


def extract_utterance(text: str) -> Extraction:
    topics: list[str] = []
    concerns: list[str] = []
    status = None
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        s = sentence.lower()
        has_concern = any(re.search(cue, s) for cue in CONCERN_CUES)
        for keyword, label in TOPIC_KEYWORDS.items():
            if keyword in s:
                if label not in topics:
                    topics.append(label)
                if has_concern and label not in concerns:
                    concerns.append(label)
        if status is None:
            for pattern, label in STATUS_PATTERNS:
                if re.search(pattern, s):
                    status = label
                    break
    return Extraction(topics=topics, concerns=concerns, status=status)


def keyword_extract_all(meetings: list[Meeting]) -> dict[str, Extraction]:
    """{utterance uid: Extraction}, e.g. 'HR_Round1#2'."""
    return {f"{u.meeting_id}#{u.index}": extract_utterance(u.text)
            for m in meetings for u in m.utterances}


# ---------------- LLM version ----------------

_SYSTEM = (
    "You read lines from a meeting and tag them. Return ONLY a JSON object like "
    '{"items":[{"i":0,"topics":["timeline"],"concerns":["timeline"]}]}. '
    "For each line give: topics = up to 3 short lowercase labels (1-3 words) for what the line "
    "is about; concerns = the subset of those topics that the speaker raises as a worry, risk or "
    "problem (empty list if none). Reuse the same label for the same idea. Skip nothing: "
    "return one item per line, using the line number as i."
)


@observe(name="extract.llm")
def _llm_chunk(lines: list[str], start: int) -> dict[int, Extraction]:
    from .llm import complete_json
    numbered = "\n".join(f"{start + i}: {t}" for i, t in enumerate(lines))
    data = complete_json(_SYSTEM, numbered)
    out: dict[int, Extraction] = {}
    for item in data.get("items", []):
        try:
            topics = [str(t).strip().lower() for t in item.get("topics", []) if str(t).strip()][:3]
            concerns = [str(t).strip().lower() for t in item.get("concerns", []) if str(t).strip()]
            concerns = [c for c in concerns if c in topics] or []
            out[int(item["i"])] = Extraction(topics=topics, concerns=concerns)
        except Exception:                                   # noqa: BLE001  skip bad items
            continue
    return out


def llm_extract_all(meetings: list[Meeting], chunk: int = 25) -> dict[str, Extraction]:
    """Same format as keyword_extract_all. Any chunk the LLM fails on uses the keyword version."""
    results: dict[str, Extraction] = {}
    for meeting in meetings:
        utts = meeting.utterances
        for start in range(0, len(utts), chunk):
            part = utts[start:start + chunk]
            try:
                tagged = _llm_chunk([u.text for u in part], start)
            except Exception:                               # noqa: BLE001
                tagged = {}
            for k, u in enumerate(part):
                ex = tagged.get(start + k)
                keyword = extract_utterance(u.text)
                if ex is None:
                    ex = keyword
                elif keyword.status:
                    ex.status = keyword.status
                results[f"{u.meeting_id}#{u.index}"] = ex
    return results
