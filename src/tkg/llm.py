"""OpenRouter client with model fall-back (works with any OpenAI-style API).

LLM_MODELS in .env is a comma-separated list. Each is tried in order; if one is
rate-limited, removed, or returns nothing, the next is used.
"""
import json
import os
import re
import time

from dotenv import load_dotenv

from .tracing import observe

load_dotenv()


class LLMUnavailable(RuntimeError):
    """No model could answer."""


_client = None


def _get_client():
    global _client
    if _client is None:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise LLMUnavailable("OPENROUTER_API_KEY is missing in .env")
        from openai import OpenAI
        _client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key, timeout=90)
    return _client


def models() -> list[str]:
    raw = os.getenv("LLM_MODELS", "openrouter/free")
    return [m.strip() for m in raw.split(",") if m.strip()]


def _is_rate_limit(error: Exception) -> bool:
    text = str(error)
    return "429" in text or "rate" in text.lower() or "503" in text or "502" in text


@observe(name="llm.chat", as_type="generation")
def chat(messages: list[dict], tools: list[dict] | None = None,
         model_order: list[str] | None = None, max_tokens: int = 1500) -> tuple[dict, str]:
    """Send a chat to the first model that answers.

    Returns (assistant_message, model_used). The message is a plain dict:
    {"role": "assistant", "content": str, "tool_calls": [...]} (tool_calls only if asked for).
    """
    client = _get_client()
    errors: list[str] = []
    for model in model_order or models():
        for attempt in range(2):
            try:
                kwargs = dict(model=model, messages=messages, temperature=0.1, max_tokens=max_tokens)
                if tools:
                    kwargs["tools"] = tools
                reply = client.chat.completions.create(**kwargs)
                msg = reply.choices[0].message
                calls = [{"id": c.id, "type": "function",
                          "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                         for c in (msg.tool_calls or [])]
                content = (msg.content or "").strip()
                if not calls and not content:
                    errors.append(f"{model}: empty reply")
                    break                                   # try the next model
                out = {"role": "assistant", "content": content}
                if calls:
                    out["tool_calls"] = calls
                return out, model
            except Exception as error:                      # noqa: BLE001
                errors.append(f"{model}: {str(error)[:160]}")
                if _is_rate_limit(error) and attempt == 0:
                    time.sleep(2)
                    continue
                break
    raise LLMUnavailable("No model answered. " + " | ".join(errors))


def complete_json(system: str, user: str) -> dict:
    """Ask for a JSON object. Uses EXTRACTION_MODEL first if it is set."""
    order = models()
    preferred = os.getenv("EXTRACTION_MODEL", "").strip()
    if preferred:
        order = [preferred] + [m for m in order if m != preferred]
    msg, _ = chat([{"role": "system", "content": system},
                   {"role": "user", "content": user}], model_order=order, max_tokens=3000)
    text = msg["content"]
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("The model did not return JSON.")
    return json.loads(text[start:end + 1])
