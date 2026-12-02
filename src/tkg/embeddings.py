"""Search by meaning. Lines are turned into number-vectors with a small free model that runs
on your own computer; the closest vectors to the question are the best matches.

If the model cannot load (for example no internet the first time), search falls back to
matching words, so the app keeps working.
"""
import re
import threading

import numpy as np

from .queries import _query, clock
from .tracing import observe

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None
_model_failed = False
_lock = threading.Lock()


def _get_model():
    global _model
    with _lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]):
    return _get_model().encode(texts, normalize_embeddings=True)


def warm_up() -> bool:
    """Load the model now so the first question is fast."""
    global _model_failed
    try:
        embed_texts(["warm up"])
        return True
    except Exception:                                        # noqa: BLE001
        _model_failed = True
        return False


def embed_all() -> int:
    """Store a meaning-vector on every Utterance of the current graph. Safe to run again."""
    global _model_failed
    rows = _query("MATCH (u:Utterance) RETURN u.uid AS uid, u.text AS text ORDER BY uid")
    if not rows:
        return 0
    try:
        vectors = embed_texts([r["text"] for r in rows])
    except Exception:                                        # noqa: BLE001
        _model_failed = True
        return 0
    payload = [{"uid": r["uid"], "embedding": [float(x) for x in v]} for r, v in zip(rows, vectors)]
    for i in range(0, len(payload), 200):
        _query_write("UNWIND $rows AS row MATCH (u:Utterance {uid: row.uid}) SET u.embedding = row.embedding",
                     rows=payload[i:i + 200])
    return len(payload)


def _query_write(cypher: str, **params):
    from .db import get_graph
    get_graph().query(cypher, params=params)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 2}


@observe()
def search_topics(question: str, department: str | None = None, start: str | None = None,
                  end: str | None = None, top_k: int = 5) -> list[dict]:
    """Lines closest in meaning to the question, with meeting, date, speaker and time."""
    rows = _query(
        "MATCH (m:Meeting)-[:HAS_UTTERANCE]->(u:Utterance) "
        "WHERE ($dept IS NULL OR toLower(m.department) = toLower($dept)) "
        "  AND ($start IS NULL OR m.date >= $start) AND ($end IS NULL OR m.date <= $end) "
        "OPTIONAL MATCH (p:Person)-[:SAID]->(u) OPTIONAL MATCH (u)-[:ABOUT]->(t:Topic) "
        "RETURN u.uid AS uid, u.text AS text, u.embedding AS embedding, u.ts AS ts, "
        "       m.meeting_id AS meeting_id, m.date AS date, p.person_id AS person_id, p.name AS name, "
        "       collect(DISTINCT t.label) AS topics",
        dept=department, start=start, end=end)
    if not rows:
        return []

    scores = None
    if not _model_failed and all(r["embedding"] is not None for r in rows):
        try:
            qv = embed_texts([question])[0]
            scores = np.array([r["embedding"] for r in rows]) @ qv      # cosine (vectors are normalised)
        except Exception:                                    # noqa: BLE001
            scores = None
    if scores is None:                                       # fall back to shared words
        q = _words(question)
        scores = np.array([len(q & _words(r["text"])) / (len(q) or 1) for r in rows])

    best = np.argsort(-scores)[:top_k]
    return [{"score": round(float(scores[i]), 2), "meeting_id": rows[i]["meeting_id"],
             "date": rows[i]["date"], "person_id": rows[i]["person_id"], "name": rows[i]["name"],
             "time": clock(rows[i]["ts"]), "text": rows[i]["text"], "topics": rows[i]["topics"]}
            for i in best]
