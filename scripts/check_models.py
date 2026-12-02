"""Test each candidate model for tool calling before you adopt it.

Usage:  python -m scripts.check_models
For each model in LLM_MODELS it asks a question that REQUIRES a tool and records whether
the model called the right one. Free models change often, so re-run this when you switch.
"""
from src.tkg.llm import chat, models
from src.tkg.tools import openai_tools

QUESTION = "Which meetings did the HR department have?"
EXPECT = {"list_meetings", "get_group_activity"}

for m in models():
    try:
        msg, _ = chat([{"role": "user", "content": QUESTION}], tools=openai_tools(),
                      model_list=[m], retries_per_model=1)
        names = [c.function.name for c in (msg.tool_calls or [])]
        verdict = "OK" if EXPECT & set(names) else "NO/WRONG TOOL CALL"
        print(f"{m:55} {verdict}  {names}")
    except Exception as error:
        print(f"{m:55} ERROR  {str(error)[:90]}")
