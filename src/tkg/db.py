"""FalkorDB connection. Settings come from the .env file.

One client is shared by the whole process. The shared sample meetings live in the
graph named TKG_GRAPH ("meetings"); every upload gets its own graph.
Which graph a request uses is decided by the APP (use_graph below), never by the LLM,
so one person's upload cannot be read by another person's question.
"""
import os
from contextlib import contextmanager
from contextvars import ContextVar

from dotenv import load_dotenv

load_dotenv()

_client = None
_current_graph: ContextVar[str | None] = ContextVar("tkg_graph", default=None)


def default_graph_name() -> str:
    return os.getenv("TKG_GRAPH", "meetings")


def get_client():
    global _client
    if _client is None:
        path = os.getenv("FALKORDB_PATH")
        if path:                                    # embedded mode (Linux/macOS)
            from redislite.falkordb_client import FalkorDB
            _client = FalkorDB(path)
        else:
            from falkordb import FalkorDB
            _client = FalkorDB(
                host=os.getenv("FALKORDB_HOST", "localhost"),
                port=int(os.getenv("FALKORDB_PORT", "6379")),
                password=os.getenv("FALKORDB_PASSWORD") or None,
            )
    return _client


def current_graph_name() -> str:
    return _current_graph.get() or default_graph_name()


def get_graph(name: str | None = None):
    """The graph to use: the one named, else the one set by use_graph(), else the default."""
    return get_client().select_graph(name or current_graph_name())


@contextmanager
def use_graph(name: str | None):
    """Run a block of code against a particular graph (None = the default one)."""
    token = _current_graph.set(name)
    try:
        yield
    finally:
        _current_graph.reset(token)


def graph_exists(name: str) -> bool:
    return name in get_client().list_graphs()


def delete_graph(name: str) -> None:
    if graph_exists(name):
        get_client().select_graph(name).delete()


def db_up() -> bool:
    try:
        get_client().list_graphs()
        return True
    except Exception:
        return False


if __name__ == "__main__":
    if db_up():
        print("FalkorDB is connected. Graphs:", get_client().list_graphs())
    else:
        print("Cannot reach FalkorDB. Is Docker running?  ->  docker compose up -d")
