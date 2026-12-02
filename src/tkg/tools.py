"""ONE list of tools, used by both the web chat (through the LLM) and the MCP server.

The LLM can only call these ready-made, read-only tools. It never writes database queries.
"""
import json

from . import queries
from .embeddings import search_topics

_S = {"type": "string"}


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


DATES = {"start": {**_S, "description": "Start date YYYY-MM-DD (optional)"},
         "end": {**_S, "description": "End date YYYY-MM-DD (optional)"}}

TOOLS: list[dict] = [
    {"name": "list_meetings",
     "description": "List the meetings that exist (id, date, department, candidate). Call this FIRST "
                    "when you do not know meeting ids, or to see what data there is.",
     "parameters": _obj({"department": _S, **DATES}), "fn": queries.list_meetings},
    {"name": "list_people",
     "description": "List the people (ids and spoken names) and their department. Use it to turn a "
                    "name like 'Priya' into a person id.",
     "parameters": _obj({"group": _S}), "fn": queries.list_people},
    {"name": "list_topics",
     "description": "List the topics found in the meetings with how often each is mentioned.",
     "parameters": _obj({}), "fn": queries.list_topics},
    {"name": "list_candidates",
     "description": "List the interview candidates and how many meetings each has.",
     "parameters": _obj({}), "fn": queries.list_candidates},
    {"name": "search_topics",
     "description": "Find the spoken lines closest in MEANING to a question. Best first step for "
                    "open questions ('who was worried about X', 'what was decided about Y').",
     "parameters": _obj({"question": _S, "department": _S, **DATES}, ["question"]), "fn": search_topics},
    {"name": "find_text",
     "description": "Find lines containing an exact word or phrase (e.g. 'salary', a name).",
     "parameters": _obj({"words": _S}, ["words"]), "fn": queries.find_text},
    {"name": "get_meeting",
     "description": "Everything about one meeting: who was there and every line said.",
     "parameters": _obj({"meeting_id": _S}, ["meeting_id"]), "fn": queries.get_meeting},
    {"name": "get_person_timeline",
     "description": "Everything one person said and every concern they raised, in date order. "
                    "Accepts a person id (Person_001) or a spoken name.",
     "parameters": _obj({"person": _S}, ["person"]), "fn": queries.get_person_timeline},
    {"name": "get_candidate_journey",
     "description": "Every interview round for a candidate, in order, with the panel and the "
                    "candidate's status at that point (e.g. 'Candidate_01').",
     "parameters": _obj({"candidate_id": _S}, ["candidate_id"]), "fn": queries.get_candidate_journey},
    {"name": "compare_meetings",
     "description": "What changed between two meetings: status, new topics, new concerns.",
     "parameters": _obj({"meeting_a": _S, "meeting_b": _S}, ["meeting_a", "meeting_b"]),
     "fn": queries.compare_meetings},
    {"name": "find_cross_group_concerns",
     "description": "Who raised a concern about a topic (e.g. 'communication'), in which department, "
                    "when and in which meeting.",
     "parameters": _obj({"topic": _S, **DATES}, ["topic"]), "fn": queries.find_cross_group_concerns},
    {"name": "get_group_activity",
     "description": "The meetings a department (e.g. 'HR') had in a date range.",
     "parameters": _obj({"group": _S, **DATES}, ["group"]), "fn": queries.get_group_activity},
    {"name": "resolve_speaker",
     "description": "Which stable person a speaker label (e.g. 'Speaker2') maps to in a meeting.",
     "parameters": _obj({"meeting_id": _S, "speaker_label": _S}, ["meeting_id", "speaker_label"]),
     "fn": queries.resolve_speaker},
]
BY_NAME = {t["name"]: t for t in TOOLS}


def openai_tools() -> list[dict]:
    """The tool list in the format OpenRouter / OpenAI expect."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in TOOLS]


def run_tool(name: str, arguments: str | dict | None, limit: int = 7000) -> str:
    """Run one tool and return JSON text. Never raises: errors come back as {"error": ...}
    so the model can correct itself."""
    tool = BY_NAME.get(name)
    if tool is None:
        return json.dumps({"error": f"Unknown tool '{name}'. Available: {sorted(BY_NAME)}"})
    try:
        args = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else (arguments or {})
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        allowed = tool["parameters"]["properties"]
        args = {k: v for k, v in args.items() if k in allowed and v not in ("", None)}
        result = tool["fn"](**args)
        text = json.dumps(result if result is not None else {"result": "not found"},
                          default=str, ensure_ascii=False)
    except TypeError as error:
        text = json.dumps({"error": f"Bad arguments: {error}"})
    except Exception as error:                               # noqa: BLE001
        text = json.dumps({"error": f"{type(error).__name__}: {error}"})
    if len(text) > limit:
        text = text[:limit] + ' ... [truncated: ask a narrower question or use filters]'
    return text
