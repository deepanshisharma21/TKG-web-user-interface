"""Write parsed meetings into FalkorDB (HLD Section 5).

Dates are stored as ISO text ('2026-09-01'). That sorts and compares correctly with
<, <=, >= in Cypher and avoids relying on FalkorDB's date functions.
"""
from .db import get_graph, rows
from .identity import assign_people
from .models import Meeting, Person
from .parser import load_transcripts

# (label, property) pairs that must be unique. Each also gets an index.
UNIQUE = [
    ("Group", "name"),
    ("Person", "person_id"),
    ("Meeting", "meeting_id"),
    ("Candidate", "candidate_id"),
    ("Utterance", "uid"),
]


def ensure_constraints(graph_name: str | None = None, extra: list[tuple[str, str]] = ()):
    """Create unique constraints (and their indexes). Safe to run again."""
    g = get_graph(graph_name)
    for label, prop in [*UNIQUE, *extra]:
        try:
            g.create_node_unique_constraint(label, prop)
        except Exception as error:          # already exists -> fine
            if "already" not in str(error).lower() and "exist" not in str(error).lower():
                raise


def _write_meeting(g, meeting: Meeting, people: dict[str, Person]):
    iso = meeting.date.isoformat()

    g.query(
        "MERGE (m:Meeting {meeting_id: $mid}) SET m.date = $date, m.department = $dept",
        params={"mid": meeting.meeting_id, "date": iso, "dept": meeting.department},
    )
    g.query("MERGE (:Group {name: $dept})", params={"dept": meeting.department})

    if meeting.candidate_id:
        g.query(
            "MATCH (m:Meeting {meeting_id: $mid}) "
            "MERGE (c:Candidate {candidate_id: $cid}) "
            "MERGE (m)-[:IS_ABOUT]->(c)",
            params={"mid": meeting.meeting_id, "cid": meeting.candidate_id},
        )

    # People who took part in this meeting
    for person_id in set(meeting.panel.values()):
        person = people.get(person_id)
        if person is None:
            continue
        g.query(
            "MATCH (m:Meeting {meeting_id: $mid}) "
            "MERGE (p:Person {person_id: $pid}) "
            "SET p.confidence = $conf "
            "MERGE (gr:Group {name: $group}) "
            "MERGE (p)-[:BELONGS_TO]->(gr) "
            "MERGE (p)-[r:TOOK_PART_IN]->(m) "
            "SET r.date = $date",
            params={"mid": meeting.meeting_id, "pid": person_id,
                    "conf": person.confidence, "group": person.group, "date": iso},
        )

    # What was said: one batched statement instead of one query per line
    utts = [
        {"uid": f"{u.meeting_id}#{u.index}", "text": u.text, "idx": u.index,
         "label": u.speaker_label, "start": u.start_sec}
        for u in meeting.utterances
    ]
    if utts:
        g.query(
            "MATCH (m:Meeting {meeting_id: $mid}) "
            "UNWIND $utts AS u "
            "MERGE (x:Utterance {uid: u.uid}) "
            "SET x.text = u.text, x.idx = u.idx, x.speaker_label = u.label, "
            "    x.start_sec = u.start, x.date = $date "
            "MERGE (m)-[:HAS_UTTERANCE]->(x)",
            params={"mid": meeting.meeting_id, "utts": utts, "date": iso},
        )
    said = [
        {"pid": u.person_id, "uid": f"{u.meeting_id}#{u.index}"}
        for u in meeting.utterances if u.person_id
    ]
    if said:
        g.query(
            "UNWIND $said AS s "
            "MATCH (p:Person {person_id: s.pid}), (u:Utterance {uid: s.uid}) "
            "MERGE (p)-[r:SAID]->(u) SET r.date = $date",
            params={"said": said, "date": iso},
        )


def load_into_graph(meetings: list[Meeting], graph_name: str | None = None):
    """Write meetings into FalkorDB. Returns speaker labels needing a human check."""
    people, unresolved = assign_people(meetings)
    ensure_constraints(graph_name)
    g = get_graph(graph_name)
    for meeting in meetings:
        _write_meeting(g, meeting, people)
    return unresolved


def print_counts(graph_name: str | None = None):
    g = get_graph(graph_name)
    print("Nodes:")
    for r in rows(g.ro_query(
        "MATCH (n) RETURN labels(n)[0] AS label, count(n) AS n ORDER BY label"
    )):
        print(f"  {r['label']}: {r['n']}")
    print("Relationships:")
    for r in rows(g.ro_query(
        "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n ORDER BY type"
    )):
        print(f"  {r['type']}: {r['n']}")


if __name__ == "__main__":
    unresolved = load_into_graph(load_transcripts())
    print("Needs human check:", unresolved)
    print_counts()
