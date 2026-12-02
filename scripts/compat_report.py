"""Compatibility report: runs every query function against FalkorDB and shows PASS / FAIL.

This is the 'port and test the Cypher queries' deliverable. Usage: python -m scripts.compat_report
"""
import time

from src.tkg import queries

CASES = [
    ("list_meetings", lambda: queries.list_meetings()),
    ("list_people", lambda: queries.list_people()),
    ("list_candidates", lambda: queries.list_candidates()),
    ("list_topics", lambda: queries.list_topics()),
    ("get_candidate_journey", lambda: queries.get_candidate_journey("Candidate_01")),
    ("get_person_timeline", lambda: queries.get_person_timeline("Person_001")),
    ("get_meeting", lambda: queries.get_meeting("HR_Round1")),
    ("compare_meetings", lambda: queries.compare_meetings("HR_Round1", "HR_Round2")),
    ("find_cross_group_concerns", lambda: queries.find_cross_group_concerns("communication")),
    ("get_group_activity", lambda: queries.get_group_activity("HR", "2026-09-01", "2026-09-30")),
    ("resolve_speaker", lambda: queries.resolve_speaker("HR_Round2", "Speaker2")),
]

print(f"{'query':32} {'result':6} {'ms':>8}  note")
for name, fn in CASES:
    t = time.perf_counter()
    try:
        out = fn()
        ok = bool(out)
        note = "" if ok else "returned empty"
        status = "PASS" if ok else "EMPTY"
    except Exception as error:
        status, note = "FAIL", str(error)[:80]
    ms = (time.perf_counter() - t) * 1000
    print(f"{name:32} {status:6} {ms:8.1f}  {note}")
