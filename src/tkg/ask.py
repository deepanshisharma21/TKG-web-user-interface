"""Plain-English question -> grounded answer.

The LLM chooses which ready-made tools to run, reads what they return, and writes the answer
ONLY from that evidence. Every step is traced in Langfuse (one trace per question).
"""
import json
import os

from .db import use_graph
from .llm import LLMUnavailable, chat
from .tools import openai_tools, run_tool
from .tracing import observe

SYSTEM = """You answer questions about meeting recordings and transcripts, using ONLY the tools provided.

How to work:
1. If you do not know meeting ids, person ids or topics, call list_meetings / list_people / list_topics first.
2. For open questions use search_topics. For an exact word use find_text. For a person use get_person_timeline.
   For a candidate's rounds use get_candidate_journey. For changes use compare_meetings.
3. Call as many tools as you need, then write the answer.

Rules for the answer:
- Use only facts returned by the tools. Never guess or add outside knowledge.
- Cite each fact like (meeting, speaker, date) and add the time in the recording if the tool gave one.
- If the tools show nothing about the question, say plainly that the meetings do not mention it.
- Be short and clear: plain sentences, a short list only if it helps. Say who said what, and when."""


def _fallback(question: str, reason: str) -> dict:
    """No AI model could answer: show the closest lines so the page still helps."""
    from .embeddings import search_topics
    hits = search_topics(question, top_k=4)
    if not hits:
        text = "The AI model is unavailable right now, and nothing matching was found in the meetings."
    else:
        lines = [f"- {h['text']} ({h['meeting_id']}, {h['name'] or h['person_id'] or 'unknown speaker'}, "
                 f"{h['date']}{', ' + h['time'] if h['time'] else ''})" for h in hits]
        text = ("The AI model is unavailable right now, so here are the closest matching lines "
                "from the meetings:\n" + "\n".join(lines))
    return {"answer": text, "model": None, "tools_used": [], "fallback": True, "note": reason[:300]}


@observe(name="ask")
def answer_question(question: str, graph: str | None = None, max_rounds: int | None = None) -> dict:
    """Returns {"answer", "model", "tools_used", "fallback"}. graph=None means the sample meetings."""
    rounds = max_rounds or int(os.getenv("MAX_TOOL_ROUNDS", "6"))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    tools_used: list[dict] = []
    model_used = None

    with use_graph(graph):
        try:
            for _ in range(rounds):
                msg, model_used = chat(messages, tools=openai_tools())
                calls = msg.get("tool_calls")
                if not calls:
                    return {"answer": msg["content"], "model": model_used,
                            "tools_used": tools_used, "fallback": False}
                messages.append(msg)
                for call in calls:
                    name, args = call["function"]["name"], call["function"]["arguments"]
                    result = run_tool(name, args)
                    tools_used.append({"tool": name, "arguments": _short(args), "result_chars": len(result)})
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            # too many rounds: ask for the answer from what was gathered
            messages.append({"role": "user", "content": "Now write the final answer from the tool results above."})
            msg, model_used = chat(messages)
            return {"answer": msg["content"], "model": model_used, "tools_used": tools_used, "fallback": False}
        except LLMUnavailable as error:
            return _fallback(question, str(error))


def _short(args) -> dict | str:
    try:
        return json.loads(args) if isinstance(args, str) else args
    except Exception:                                        # noqa: BLE001
        return str(args)[:200]


if __name__ == "__main__":
    from .tracing import flush
    print("Ask about your meetings (empty line to quit).")
    while True:
        q = input("\n> ").strip()
        if not q:
            break
        out = answer_question(q)
        print(out["answer"])
        print(f"\n[model: {out['model']}, tools: {[t['tool'] for t in out['tools_used']]}]")
    flush()
