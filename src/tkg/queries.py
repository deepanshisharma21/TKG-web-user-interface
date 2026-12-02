"""Ready-made graph questions. Each returns the answer WITH the meeting, speaker, date
(and time in the recording, if known) it came from, so nothing is made up.

All queries are read-only and use parameters; the LLM never writes database queries.
"""
from .db import get_graph
from .tracing import observe


@observe(name="falkordb-query", capture_output=False)
def _query(cypher: str, **params) -> list[dict]:
    try:
        res = get_graph().ro_query(cypher, params=params)
    except Exception as error:                               # noqa: BLE001
        if "empty key" in str(error):                        # graph has not been created yet
            return []
        raise
    columns = [h[1] for h in res.header]
    return [dict(zip(columns, row)) for row in res.result_set]


def clock(seconds) -> str | None:
    """72.4 -> '01:12'"""
    if seconds is None:
        return None
    s = int(seconds)
    return f"{s // 60:02d}:{s % 60:02d}"


@observe()
def list_meetings(department: str | None = None, start: str | None = None,
                  end: str | None = None) -> list[dict]:
    """All meetings (optionally one department / a date range), oldest first."""
    return _query(
        "MATCH (m:Meeting) WHERE ($dept IS NULL OR toLower(m.department) = toLower($dept)) "
        "  AND ($start IS NULL OR m.date >= $start) AND ($end IS NULL OR m.date <= $end) "
        "OPTIONAL MATCH (m)-[:IS_ABOUT]->(c:Candidate) "
        "OPTIONAL MATCH (p:Person)-[:TOOK_PART_IN]->(m) "
        "RETURN m.meeting_id AS meeting_id, m.date AS date, m.department AS department, "
        "       c.candidate_id AS candidate, count(DISTINCT p) AS attendees ORDER BY m.date, m.meeting_id",
        dept=department, start=start, end=end)


@observe()
def list_people(group: str | None = None) -> list[dict]:
    """Everyone in the data, with a name if one was spoken."""
    return _query(
        "MATCH (p:Person)-[:BELONGS_TO]->(g:Group) "
        "WHERE $group IS NULL OR toLower(g.name) = toLower($group) "
        "OPTIONAL MATCH (p)-[:TOOK_PART_IN]->(m:Meeting) "
        "RETURN p.person_id AS person_id, p.name AS name, g.name AS group, "
        "       count(DISTINCT m) AS meetings ORDER BY p.person_id", group=group)


@observe()
def list_topics() -> list[dict]:
    """Every topic that was tagged, with how many lines mention it."""
    return _query("MATCH (t:Topic) OPTIONAL MATCH (u:Utterance)-[:ABOUT]->(t) "
                  "RETURN t.label AS topic, count(u) AS mentions ORDER BY mentions DESC, topic")


@observe()
def list_candidates() -> list[dict]:
    return _query("MATCH (c:Candidate)<-[:IS_ABOUT]-(m:Meeting) "
                  "RETURN c.candidate_id AS candidate, count(m) AS meetings ORDER BY candidate")


def _find_person_ids(who: str) -> list[str]:
    rows = _query("MATCH (p:Person) WHERE toLower(p.person_id) = toLower($w) "
                  "   OR (p.name IS NOT NULL AND toLower(p.name) CONTAINS toLower($w)) "
                  "RETURN p.person_id AS pid ORDER BY pid", w=who)
    return [r["pid"] for r in rows]


@observe()
def get_candidate_journey(candidate_id: str) -> list[dict]:
    """Every round for one candidate, oldest first, with panel and status at that time."""
    rows = _query(
        "MATCH (c:Candidate)<-[:IS_ABOUT]-(m:Meeting) WHERE toLower(c.candidate_id) = toLower($cid) "
        "OPTIONAL MATCH (c)-[:HAS_STATUS]->(s:StatusFact) "
        "  WHERE s.valid_from <= m.date AND (s.valid_to IS NULL OR m.date < s.valid_to) "
        "OPTIONAL MATCH (p:Person)-[:TOOK_PART_IN]->(m) "
        "RETURN m.meeting_id AS meeting_id, m.date AS date, m.department AS department, "
        "       collect(DISTINCT p.person_id) AS panel, s.status AS status ORDER BY m.date",
        cid=candidate_id)
    return [{**r, "panel": sorted(r["panel"])} for r in rows]


@observe()
def get_person_timeline(person: str) -> dict:
    """Everything one person said and every concern they raised, in date order.
    'person' can be a person id (Person_001) or a spoken name (Priya)."""
    ids = _find_person_ids(person)
    if not ids:
        return {"person": person, "matched": [], "said": [], "concerns": []}
    said = _query(
        "MATCH (p:Person)-[:SAID]->(u:Utterance)<-[:HAS_UTTERANCE]-(m:Meeting) WHERE p.person_id IN $ids "
        "RETURN p.person_id AS person_id, m.date AS date, m.meeting_id AS meeting_id, "
        "       m.department AS department, u.idx AS idx, u.ts AS ts, u.text AS text "
        "ORDER BY m.date, m.meeting_id, u.idx", ids=ids)
    concerns = _query(
        "MATCH (p:Person)-[r:RAISED_CONCERN]->(t:Topic) WHERE p.person_id IN $ids "
        "RETURN p.person_id AS person_id, r.date AS date, r.meeting_id AS meeting_id, t.label AS topic "
        "ORDER BY r.date", ids=ids)
    for r in said:
        r["time"] = clock(r.pop("ts"))
    return {"person": person, "matched": ids, "said": said, "concerns": concerns}


@observe()
def get_meeting(meeting_id: str) -> dict | None:
    """Who was in one meeting and what was said, line by line."""
    head = _query(
        "MATCH (m:Meeting) WHERE toLower(m.meeting_id) = toLower($mid) "
        "OPTIONAL MATCH (m)-[:IS_ABOUT]->(c:Candidate) "
        "RETURN m.meeting_id AS meeting_id, m.date AS date, m.department AS department, "
        "       c.candidate_id AS candidate", mid=meeting_id)
    if not head:
        return None
    mid = head[0]["meeting_id"]
    attendees = _query("MATCH (p:Person)-[:TOOK_PART_IN]->(:Meeting {meeting_id: $mid}) "
                       "RETURN p.person_id AS person_id, p.name AS name ORDER BY person_id", mid=mid)
    lines = _query(
        "MATCH (:Meeting {meeting_id: $mid})-[:HAS_UTTERANCE]->(u:Utterance) "
        "OPTIONAL MATCH (p:Person)-[:SAID]->(u) "
        "RETURN u.idx AS idx, p.person_id AS person_id, p.name AS name, u.ts AS ts, u.text AS text "
        "ORDER BY u.idx", mid=mid)
    for r in lines:
        r["time"] = clock(r.pop("ts"))
    return {**head[0], "attendees": attendees, "lines": lines}


def _meeting_summary(meeting_id: str) -> dict | None:
    head = _query("MATCH (m:Meeting) WHERE toLower(m.meeting_id) = toLower($mid) "
                  "RETURN m.meeting_id AS mid, m.date AS date", mid=meeting_id)
    if not head:
        return None
    mid = head[0]["mid"]
    status = _query("MATCH (m:Meeting {meeting_id: $mid})-[:IS_ABOUT]->(c:Candidate)-[:HAS_STATUS]->(s:StatusFact) "
                    "WHERE s.valid_from <= m.date AND (s.valid_to IS NULL OR m.date < s.valid_to) "
                    "RETURN s.status AS status", mid=mid)
    topics = _query("MATCH (:Meeting {meeting_id: $mid})-[:HAS_UTTERANCE]->(:Utterance)-[:ABOUT]->(t:Topic) "
                    "RETURN DISTINCT t.label AS topic ORDER BY topic", mid=mid)
    concerns = _query("MATCH (p:Person)-[r:RAISED_CONCERN {meeting_id: $mid}]->(t:Topic) "
                      "RETURN t.label AS topic, collect(DISTINCT p.person_id) AS raised_by ORDER BY topic", mid=mid)
    return {"meeting_id": mid, "date": head[0]["date"],
            "status": status[0]["status"] if status else None,
            "topics": [t["topic"] for t in topics],
            "concerns": {c["topic"]: sorted(c["raised_by"]) for c in concerns}}


@observe()
def compare_meetings(meeting_a: str, meeting_b: str) -> dict | None:
    """What changed between two meetings: status, topics and concerns."""
    a, b = _meeting_summary(meeting_a), _meeting_summary(meeting_b)
    if a is None or b is None:
        return None
    if a["date"] > b["date"]:                                # always compare older -> newer
        a, b = b, a
    same_series = bool(_query(
        "MATCH (:Meeting {meeting_id: $a})-[:PART_OF_SERIES]->(s)<-[:PART_OF_SERIES]-(:Meeting {meeting_id: $b}) "
        "RETURN s.name AS name", a=a["meeting_id"], b=b["meeting_id"]))
    return {"earlier": a, "later": b, "same_series": same_series,
            "changes": {
                "status": None if a["status"] == b["status"] else f"{a['status']} -> {b['status']}",
                "new_topics": sorted(set(b["topics"]) - set(a["topics"])),
                "dropped_topics": sorted(set(a["topics"]) - set(b["topics"])),
                "new_concerns": sorted(set(b["concerns"]) - set(a["concerns"])),
                "concerns_no_longer_raised": sorted(set(a["concerns"]) - set(b["concerns"]))}}


@observe()
def find_cross_group_concerns(topic: str, start: str | None = None, end: str | None = None) -> dict:
    """Who raised a concern about a topic, in which department, when and where.
    The topic matches loosely ('communication' finds 'communication skills')."""
    rows = _query(
        "MATCH (p:Person)-[r:RAISED_CONCERN]->(t:Topic) WHERE toLower(t.label) CONTAINS toLower($topic) "
        "  AND ($start IS NULL OR r.date >= $start) AND ($end IS NULL OR r.date <= $end) "
        "MATCH (p)-[:BELONGS_TO]->(g:Group) OPTIONAL MATCH (u:Utterance {uid: r.uid}) "
        "RETURN r.date AS date, g.name AS group, p.person_id AS person_id, p.name AS name, "
        "       r.meeting_id AS meeting_id, t.label AS topic, u.ts AS ts, u.text AS quote "
        "ORDER BY r.date, p.person_id", topic=topic, start=start, end=end)
    for r in rows:
        r["time"] = clock(r.pop("ts"))
    return {"topic": topic, "groups": sorted({r["group"] for r in rows}), "raised": rows}


@observe()
def get_group_activity(group: str, start: str | None = None, end: str | None = None) -> list[dict]:
    """The meetings a department had in a date range."""
    return list_meetings(department=group, start=start, end=end)


@observe()
def find_text(words: str, limit: int = 8) -> list[dict]:
    """Lines that contain the exact word or phrase (case-insensitive)."""
    rows = _query(
        "MATCH (m:Meeting)-[:HAS_UTTERANCE]->(u:Utterance) WHERE toLower(u.text) CONTAINS toLower($w) "
        "OPTIONAL MATCH (p:Person)-[:SAID]->(u) "
        "RETURN m.meeting_id AS meeting_id, m.date AS date, p.person_id AS person_id, p.name AS name, "
        "       u.ts AS ts, u.text AS text ORDER BY m.date, u.idx LIMIT $limit", w=words, limit=limit)
    for r in rows:
        r["time"] = clock(r.pop("ts"))
    return rows


@observe()
def resolve_speaker(meeting_id: str, speaker_label: str) -> dict:
    """Which stable Person a speaker label maps to. If unsure, says so."""
    rows = _query(
        "MATCH (:Meeting {meeting_id: $mid})-[:HAS_UTTERANCE]->(u:Utterance {speaker_label: $label}) "
        "OPTIONAL MATCH (p:Person)-[:SAID]->(u) RETURN DISTINCT p.person_id AS person_id",
        mid=meeting_id, label=speaker_label)
    ids = [r["person_id"] for r in rows if r["person_id"]]
    status = "speaker_not_found" if not rows else ("resolved" if len(ids) == 1 else "needs_human_check")
    return {"meeting_id": meeting_id, "speaker_label": speaker_label,
            "person_id": ids[0] if len(ids) == 1 else None, "status": status}
