"""The question loop and the web API, with a pretend AI model (no key, no internet)."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from src import tkg
from src.tkg import ask as ask_module, llm
from src.tkg.llm import LLMUnavailable


def _call(name, args, id_="c1"):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def _final(text):
    return {"role": "assistant", "content": text}


class Script:
    """Stands in for llm.chat: returns prepared replies one by one."""
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, tools=None, **_):
        self.seen.append([dict(m) for m in messages])
        return self.replies.pop(0), "fake-model"


def test_loop_runs_tool_then_answers(sample_graph, monkeypatch):
    script = Script(_call("get_candidate_journey", {"candidate_id": "Candidate_01"}),
                    _final("It went from on hold to move forward (HR_Round2, 2026-09-08)."))
    monkeypatch.setattr(ask_module, "chat", script)
    out = ask_module.answer_question("How did Candidate_01's status change?")
    assert "move forward" in out["answer"] and out["model"] == "fake-model" and not out["fallback"]
    assert out["tools_used"][0]["tool"] == "get_candidate_journey"
    tool_msg = [m for m in script.seen[1] if m["role"] == "tool"][0]
    assert "on hold" in tool_msg["content"]                        # the model really was given the evidence


def test_loop_survives_a_bad_tool_call(sample_graph, monkeypatch):
    script = Script(_call("made_up_tool", {}), _final("Sorry, nothing found."))
    monkeypatch.setattr(ask_module, "chat", script)
    out = ask_module.answer_question("anything")
    assert out["answer"] == "Sorry, nothing found."
    assert "Unknown tool" in [m for m in script.seen[1] if m["role"] == "tool"][0]["content"]


def test_loop_stops_after_max_rounds(sample_graph, monkeypatch):
    replies = [_call("list_meetings", {}, f"c{i}") for i in range(3)] + [_final("Done.")]
    monkeypatch.setattr(ask_module, "chat", Script(*replies))
    assert ask_module.answer_question("x", max_rounds=3)["answer"] == "Done."


def test_no_model_gives_fallback_with_evidence(sample_graph, monkeypatch):
    def boom(*a, **k):
        raise LLMUnavailable("all models failed")
    monkeypatch.setattr(ask_module, "chat", boom)
    out = ask_module.answer_question("who struggled with communication")
    assert out["fallback"] and "closest matching lines" in out["answer"] and "HR_Round1" in out["answer"]


def test_model_fallback_order(monkeypatch):
    calls = []

    class Msg:
        def __init__(self, content): self.content, self.tool_calls = content, None

    class Completions:
        def create(self, model, **k):
            calls.append(model)
            if model == "model-a":
                raise RuntimeError("Error code: 404 - model removed")
            return type("R", (), {"choices": [type("C", (), {"message": Msg("hello")})()]})()

    fake = type("F", (), {"chat": type("Ch", (), {"completions": Completions()})()})()
    monkeypatch.setattr(llm, "_client", fake)
    msg, used = llm.chat([{"role": "user", "content": "hi"}])
    assert used == "model-b" and msg["content"] == "hello" and calls == ["model-a", "model-b"]


def test_empty_model_reply_moves_to_next_model(monkeypatch):
    class Msg:
        def __init__(self, c): self.content, self.tool_calls = c, None

    class Completions:
        def create(self, model, **k):
            return type("R", (), {"choices": [type("C", (), {"message": Msg("" if model == "model-a" else "ok")})()]})()

    monkeypatch.setattr(llm, "_client", type("F", (), {"chat": type("Ch", (), {"completions": Completions()})()})())
    assert llm.chat([{"role": "user", "content": "hi"}])[1] == "model-b"


# ---------------- web API ----------------

@pytest.fixture()
def client(sample_graph, monkeypatch):
    from src.tkg import api
    monkeypatch.setattr(api, "answer_question",
                        lambda q, graph=None: {"answer": f"stub answer for {q} on {graph}", "model": "fake",
                                               "tools_used": [], "fallback": False})
    return TestClient(api.app)


def test_page_and_health(client):
    assert "Ask your meetings" in client.get("/").text
    h = client.get("/health").json()
    assert h["falkordb"] and h["samples_loaded"] and ".mp3" in h["supported_files"]


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    assert client.post("/ask", json={"question": "hi", "upload_id": "deadbeef"}).status_code == 404
    assert client.post("/ask", json={"question": "hi", "upload_id": "../../x"}).status_code == 404
    assert client.post("/ask", json={"question": "hi"}).json()["answer"].startswith("stub answer")


def _wait(client, job_id):
    for _ in range(100):
        job = client.get(f"/upload/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.1)
    raise AssertionError("upload did not finish")


def test_upload_transcript_ask_and_delete(client):
    text = b"Priya: We should launch next week.\nRahul: I have a concern, communication was unclear.\nPriya: Then we move the date."
    job = _wait(client, client.post("/upload", files={"file": ("Launch standup.txt", text)}).json()["job_id"])
    assert job["status"] == "done", job
    res = job["result"]
    assert res["lines"] == 3 and res["speakers"] == 2 and res["meeting_id"] == "Launch_standup"

    uid = res["upload_id"]
    answer = client.post("/ask", json={"question": "what happened?", "upload_id": uid}).json()["answer"]
    assert f"upload_{uid}" in answer                                # the question ran on the private graph

    from src.tkg import queries
    from src.tkg.db import use_graph
    with use_graph(f"upload_{uid}"):
        who = queries.get_person_timeline("priya")                  # plain names work
        assert len(who["said"]) == 2
        assert queries.find_cross_group_concerns("communication")["raised"][0]["name"] == "Rahul"
    with use_graph(None):
        assert queries.find_text("launch next week") == []          # sample meetings are untouched

    assert client.delete(f"/upload/{uid}").json() == {"deleted": uid}
    assert client.post("/ask", json={"question": "x", "upload_id": uid}).status_code == 404


def test_upload_rejects_bad_files(client):
    assert client.post("/upload", files={"file": ("virus.exe", b"x")}).status_code == 400
    job = _wait(client, client.post("/upload", files={"file": ("empty.txt", b"   ")}).json()["job_id"])
    assert job["status"] == "error" and "no readable text" in job["message"]
    assert client.get("/upload/nope").status_code == 404


def test_subtitles_keep_times(client):
    srt = b"1\n00:00:05,000 --> 00:00:08,000\nWelcome everyone.\n\n2\n00:01:12,000 --> 00:01:15,000\nThe budget is a worry.\n"
    job = _wait(client, client.post("/upload", files={"file": ("call.srt", srt)}).json()["job_id"])
    assert job["status"] == "done", job
    from src.tkg import queries
    from src.tkg.db import use_graph
    with use_graph(f"upload_{job['result']['upload_id']}"):
        lines = queries.get_meeting("call")["lines"]
    assert [l["time"] for l in lines] == ["00:05", "01:12"]
    client.delete(f"/upload/{job['result']['upload_id']}")


def test_audio_path_with_pretend_speech_to_text(client, monkeypatch):
    from src.tkg import ingest
    monkeypatch.setattr(ingest, "transcribe", lambda p: [(0.0, 4.0, "Hello team."), (5.0, 9.0, "Budget is a worry.")])
    monkeypatch.setattr(ingest, "diarize", lambda p: [(0.0, 4.5, "SPEAKER_00"), (4.5, 10.0, "SPEAKER_01")])
    job = _wait(client, client.post("/upload", files={"file": ("call.mp3", b"fake audio")}).json()["job_id"])
    assert job["status"] == "done", job
    assert job["result"]["speakers"] == 2 and "told apart" in job["result"]["note"]
    client.delete(f"/upload/{job['result']['upload_id']}")
