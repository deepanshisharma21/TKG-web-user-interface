"""No database needed: parser, extraction, tools."""
import datetime as dt
import json

import pytest

from src.tkg import tools
from src.tkg.extraction import extract_utterance
from src.tkg.parser import parse_loose, parse_transcript


def test_parser_reads_header_and_lines():
    text = ("MEETING: M1\nDATE: 2026-01-02\nDEPARTMENT: HR\nCANDIDATE: none\n"
            "PANEL: Speaker1=Person_009\n---\nSpeaker1: Hello there.")
    m = parse_transcript(text)
    assert m.meeting_id == "M1" and m.candidate_id is None
    assert m.panel == {"Speaker1": "Person_009"}
    assert len(m.utterances) == 1 and m.utterances[0].person_id is None


def test_parser_rejects_missing_separator():
    with pytest.raises(ValueError):
        parse_transcript("MEETING: M1\nDATE: 2026-01-02")


def test_loose_parser_names_and_plain_text():
    m = parse_loose("Priya: Hi all.\nRahul: Hello.\nPriya: Let us start.", "Standup", dt.date(2026, 1, 1), unique="ab")
    assert len(m.utterances) == 3 and len(m.panel) == 2
    assert sorted(m.names.values()) == ["Priya", "Rahul"]
    plain = parse_loose("Just some words\nand more words", "Note", dt.date(2026, 1, 1), unique="cd")
    assert len(plain.panel) == 1 and len(plain.utterances) == 2
    with pytest.raises(ValueError):
        parse_loose("   \n  ", "Empty", dt.date(2026, 1, 1))


def test_extraction_concern_vs_no_concern():
    clear = extract_utterance("Communication was much clearer this time.")
    assert clear.topics == ["communication skills"] and clear.concerns == []
    mixed = extract_utterance("Agreed, communication was unclear. Technical skills look good though.")
    assert mixed.topics == ["communication skills", "technical skills"]
    assert mixed.concerns == ["communication skills"]


def test_extraction_status():
    assert extract_utterance("let us put the candidate on hold for now.").status == "on hold"
    assert extract_utterance("I recommend we move forward.").status == "move forward"
    assert extract_utterance("Tell us about your last project.").status is None


def test_tool_schemas_are_valid():
    specs = tools.openai_tools()
    assert len(specs) == len(tools.TOOLS) >= 10
    for s in specs:
        assert s["type"] == "function" and s["function"]["name"] and s["function"]["description"]
        assert s["function"]["parameters"]["type"] == "object"


def test_run_tool_never_raises():
    assert "Unknown tool" in tools.run_tool("nope", "{}")
    assert "error" in json.loads(tools.run_tool("search_topics", "{}"))          # missing argument
    assert "error" in json.loads(tools.run_tool("find_text", "not json"))
