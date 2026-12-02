"""Langfuse tracing. Keys come from .env. If they are missing, tracing is off and
the project works exactly the same."""
import os

from dotenv import load_dotenv

load_dotenv()

ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

if ENABLED:
    from langfuse import get_client, observe
else:
    def observe(*args, **kwargs):
        """Does nothing when tracing is off. Works as @observe and @observe(...)."""
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def wrap(fn):
            return fn
        return wrap

    def get_client():
        return None


def flush():
    """Send waiting traces. Call before a short script ends."""
    client = get_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            pass


if __name__ == "__main__":
    from .db import db_up

    print("FalkorDB reachable:", db_up())

    @observe(name="tkg-hello")
    def hello():
        return "tracing works"

    print("Tracing enabled:", ENABLED)
    print(hello())
    flush()
    print("Done. In Langfuse open Tracing and look for a trace named tkg-hello.")
