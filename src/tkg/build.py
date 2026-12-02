"""Builds the graph: meetings, people, what was said, series, topics, concerns, status history.

    python -m src.tkg.build              load the sample transcripts in data/transcripts
    python -m src.tkg.build --llm        same, but let the LLM tag topics/concerns
    python -m src.tkg.build --reset      delete the sample graph first (clean start)

Every date is stored as plain text 'YYYY-MM-DD'. Such dates compare correctly with < and >=,
so no database date functions are needed.
"""
import re
import sys

from .db import delete_graph, get_graph, use_graph
from .extraction import Extraction, keyword_extract_all, llm_extract_all
from .identity import assign_people
from .models import Meeting, StatusFact
from .parser import load_transcripts

INDEXES = [("Meeting", "meeting_id"), ("Person", "person_id"), ("Utterance", "uid"),
           ("Candidate", "candidate_id"), ("Group", "name"), ("Topic", "label"),
           ("StatusFact", "fact_id"), ("MeetingSeries", "name")]


def _run(cypher: str, **params):
    return get_graph().query(cypher, params=params)


def _batches(rows: list[dict], size: int = 200):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def _bulk(cypher: str, rows: list[dict]):
    for batch in _batches(rows):
        _run(cypher, rows=batch)


def ensure_indexes():
    for label, prop in INDEXES:
        try:
            _run(f"CREATE INDEX FOR (n:{label}) ON (n.{prop})")
        except Exception:                                   # noqa: BLE001  already exists
            pass


def series_name(meeting_id: str) -> str:
    """ASSUMPTION: 'HR_Round1' and 'HR_Round2' are in series 'HR_Round' (name minus trailing number)."""
    return re.sub(r"\d+$", "", meeting_id).rstrip("_- ") or meeting_id


def fact_id(fact: StatusFact) -> str:
    return f"{fact.subject_id}|{fact.status}|{fact.valid_from.isoformat()}"


def build_status_facts(meetings: list[Meeting], results: dict[str, Extraction]) -> list[StatusFact]:
    """A status timeline per candidate. Unchanged status = no new fact. A change closes the
    old fact (valid_to) and the new one points back to it. Meetings must be in date order."""
    facts: list[StatusFact] = []
    current: dict[str, StatusFact] = {}
    for meeting in meetings:
        cid = meeting.candidate_id
        if not cid:
            continue
        status = None
        for utt in meeting.utterances:                       # last status in the meeting wins
            ex = results.get(f"{utt.meeting_id}#{utt.index}")
            if ex and ex.status:
                status = ex.status
        if status is None:
            continue
        previous = current.get(cid)
        if previous and previous.status == status:
            continue
        fact = StatusFact(subject_id=cid, status=status, valid_from=meeting.date,
                          source_meeting_id=meeting.meeting_id)
        if previous:
            previous.valid_to = meeting.date
            fact.replaces = fact_id(previous)
        facts.append(fact)
        current[cid] = fact
    return facts


def write_graph(meetings: list[Meeting], people: dict, results: dict[str, Extraction],
                facts: list[StatusFact]):
    ensure_indexes()
    iso = lambda m: m.date.isoformat()                       # noqa: E731

    _bulk("UNWIND $rows AS row MERGE (m:Meeting {meeting_id: row.mid}) "
          "SET m.date = row.date, m.department = row.dept "
          "MERGE (:Group {name: row.dept})",
          [{"mid": m.meeting_id, "date": iso(m), "dept": m.department} for m in meetings])

    _bulk("UNWIND $rows AS row MATCH (m:Meeting {meeting_id: row.mid}) "
          "MERGE (c:Candidate {candidate_id: row.cid}) MERGE (m)-[:IS_ABOUT]->(c)",
          [{"mid": m.meeting_id, "cid": m.candidate_id} for m in meetings if m.candidate_id])

    rows = []
    for m in meetings:
        for pid in sorted(set(m.panel.values()) | {u.person_id for u in m.utterances if u.person_id}):
            p = people.get(pid)
            if p:
                rows.append({"mid": m.meeting_id, "pid": pid, "conf": p.confidence,
                             "group": p.group or m.department, "date": iso(m), "name": p.name})
    _bulk("UNWIND $rows AS row MATCH (m:Meeting {meeting_id: row.mid}) "
          "MERGE (p:Person {person_id: row.pid}) SET p.confidence = row.conf, p.name = row.name "
          "MERGE (g:Group {name: row.group}) MERGE (p)-[:BELONGS_TO]->(g) "
          "MERGE (p)-[r:TOOK_PART_IN]->(m) SET r.date = row.date", rows)

    utts = [{"mid": u.meeting_id, "uid": f"{u.meeting_id}#{u.index}", "text": u.text, "idx": u.index,
             "label": u.speaker_label, "date": u.date.isoformat(), "ts": u.start_sec}
            for m in meetings for u in m.utterances]
    _bulk("UNWIND $rows AS row MATCH (m:Meeting {meeting_id: row.mid}) "
          "MERGE (u:Utterance {uid: row.uid}) "
          "SET u.text = row.text, u.idx = row.idx, u.speaker_label = row.label, "
          "    u.date = row.date, u.ts = row.ts "
          "MERGE (m)-[:HAS_UTTERANCE]->(u)", utts)

    _bulk("UNWIND $rows AS row MATCH (p:Person {person_id: row.pid}), (u:Utterance {uid: row.uid}) "
          "MERGE (p)-[r:SAID]->(u) SET r.date = row.date",
          [{"pid": u.person_id, "uid": f"{u.meeting_id}#{u.index}", "date": u.date.isoformat()}
           for m in meetings for u in m.utterances if u.person_id])

    # topics and concerns
    about, raised = [], []
    for m in meetings:
        for u in m.utterances:
            uid = f"{u.meeting_id}#{u.index}"
            ex = results.get(uid)
            if not ex:
                continue
            about += [{"uid": uid, "label": t} for t in ex.topics]
            if u.person_id:
                raised += [{"pid": u.person_id, "label": t, "uid": uid,
                            "date": u.date.isoformat(), "mid": m.meeting_id} for t in ex.concerns]
    _bulk("UNWIND $rows AS row MATCH (u:Utterance {uid: row.uid}) "
          "MERGE (t:Topic {label: row.label}) MERGE (u)-[:ABOUT]->(t)", about)
    _bulk("UNWIND $rows AS row MATCH (p:Person {person_id: row.pid}) "
          "MERGE (t:Topic {label: row.label}) "
          "MERGE (p)-[r:RAISED_CONCERN {uid: row.uid}]->(t) "
          "SET r.date = row.date, r.meeting_id = row.mid", raised)

    # status history
    _bulk("UNWIND $rows AS row MERGE (s:StatusFact {fact_id: row.fid}) "
          "SET s.status = row.status, s.valid_from = row.vf, s.valid_to = row.vt "
          "WITH s, row MATCH (c:Candidate {candidate_id: row.cid}) MERGE (c)-[:HAS_STATUS]->(s) "
          "WITH s, row MATCH (m:Meeting {meeting_id: row.mid}) MERGE (s)-[:STATED_IN]->(m)",
          [{"fid": fact_id(f), "status": f.status, "vf": f.valid_from.isoformat(),
            "vt": f.valid_to.isoformat() if f.valid_to else None, "cid": f.subject_id,
            "mid": f.source_meeting_id} for f in facts])
    _bulk("UNWIND $rows AS row MATCH (n:StatusFact {fact_id: row.new}), (o:StatusFact {fact_id: row.old}) "
          "MERGE (n)-[:REPLACES]->(o)",
          [{"new": fact_id(f), "old": f.replaces} for f in facts if f.replaces])

    # series
    groups: dict[str, list[Meeting]] = {}
    for m in meetings:
        groups.setdefault(series_name(m.meeting_id), []).append(m)
    _bulk("UNWIND $rows AS row MATCH (m:Meeting {meeting_id: row.mid}) "
          "MERGE (s:MeetingSeries {name: row.name}) MERGE (m)-[:PART_OF_SERIES]->(s)",
          [{"mid": m.meeting_id, "name": n} for n, ms in groups.items() for m in ms])
    pairs = []
    for ms in groups.values():
        ms.sort(key=lambda x: x.date)
        pairs += [{"newer": b.meeting_id, "older": a.meeting_id, "date": b.date.isoformat()}
                  for a, b in zip(ms, ms[1:])]
    _bulk("UNWIND $rows AS row MATCH (n:Meeting {meeting_id: row.newer}), (o:Meeting {meeting_id: row.older}) "
          "MERGE (n)-[r:COMES_AFTER]->(o) SET r.date = row.date", pairs)


def load_meetings(meetings: list[Meeting], graph: str | None = None, use_llm: bool = False,
                  embed: bool = True) -> dict:
    """Put meetings into a graph (None = the default 'meetings' graph). Safe to run again."""
    meetings = sorted(meetings, key=lambda m: m.date)
    people, unresolved = assign_people(meetings)
    results = llm_extract_all(meetings) if use_llm else keyword_extract_all(meetings)
    facts = build_status_facts(meetings, results)
    with use_graph(graph):
        write_graph(meetings, people, results, facts)
        embedded = 0
        if embed:
            from .embeddings import embed_all
            embedded = embed_all()
    return {"meetings": len(meetings), "people": len(people), "unresolved": unresolved,
            "lines": sum(len(m.utterances) for m in meetings), "embedded": embedded}


def print_counts():
    g = get_graph()
    print("Nodes:")
    for label, n in g.ro_query("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS n ORDER BY label").result_set:
        print(f"  {label}: {n}")
    print("Relationships:")
    for kind, n in g.ro_query("MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS n ORDER BY type").result_set:
        print(f"  {kind}: {n}")


if __name__ == "__main__":
    if "--reset" in sys.argv:
        from .db import default_graph_name
        delete_graph(default_graph_name())
        print("Old graph deleted.")
    info = load_meetings(load_transcripts(), use_llm="--llm" in sys.argv)
    print("Needs human check:", info["unresolved"])
    print(f"Loaded {info['meetings']} meetings, {info['people']} people, "
          f"{info['lines']} lines ({info['embedded']} embedded).")
    print_counts()
