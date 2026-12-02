"""Database tests: the question tools against the sample meetings (FalkorDB must be running)."""
from src.tkg import queries, tools
from src.tkg.embeddings import search_topics


def test_candidate_journey_has_status_over_time(sample_graph):
    rows = queries.get_candidate_journey("Candidate_01")
    assert [(r["meeting_id"], r["status"]) for r in rows] == [("HR_Round1", "on hold"), ("HR_Round2", "move forward")]
    assert rows[0]["panel"] == ["Person_001", "Person_002"]


def test_compare_meetings(sample_graph):
    c = queries.compare_meetings("HR_Round2", "HR_Round1")        # order given does not matter
    assert c["earlier"]["meeting_id"] == "HR_Round1" and c["same_series"] is True
    assert c["changes"]["status"] == "on hold -> move forward"
    assert "system design" in c["changes"]["new_concerns"]
    assert queries.compare_meetings("HR_Round1", "Nope") is None


def test_cross_group_concerns_loose_topic(sample_graph):
    f = queries.find_cross_group_concerns("communication")        # finds 'communication skills'
    assert f["groups"] == ["Engineering", "HR"]
    assert queries.find_cross_group_concerns("communication", "2026-09-09", "2026-09-30")["groups"] == ["Engineering"]


def test_listing_tools_for_free_form_questions(sample_graph):
    assert [m["meeting_id"] for m in queries.list_meetings()] == ["HR_Round1", "HR_Round2", "Eng_Sync1"]
    assert {t["topic"] for t in queries.list_topics()} >= {"communication skills", "system design"}
    assert queries.list_candidates() == [{"candidate": "Candidate_01", "meetings": 2}]
    assert len(queries.list_people()) == 5
    assert [m["meeting_id"] for m in queries.get_group_activity("hr", "2026-09-01", "2026-09-30")] == ["HR_Round1", "HR_Round2"]


def test_person_timeline_and_meeting_and_speaker(sample_graph):
    t = queries.get_person_timeline("person_001")                  # case-insensitive
    assert len(t["said"]) == 4 and t["concerns"][0]["topic"] == "communication skills"
    m = queries.get_meeting("hr_round1")
    assert m["candidate"] == "Candidate_01" and len(m["lines"]) == 4
    assert queries.resolve_speaker("HR_Round2", "Speaker2")["person_id"] == "Person_003"
    assert queries.resolve_speaker("HR_Round2", "Speaker9")["status"] == "speaker_not_found"
    assert queries.get_meeting("Nope") is None


def test_text_search_finds_words_and_not_salary(sample_graph):
    assert len(queries.find_text("communication")) >= 4
    assert queries.find_text("salary") == []


def test_meaning_search_returns_evidence(sample_graph):
    hits = search_topics("who struggled with communication", top_k=2)    # word-match fallback if no model
    assert hits and {"meeting_id", "date", "person_id", "text"} <= hits[0].keys()


def test_run_tool_returns_json(sample_graph):
    import json
    out = json.loads(tools.run_tool("get_candidate_journey", '{"candidate_id": "Candidate_01"}'))
    assert out[0]["meeting_id"] == "HR_Round1"
