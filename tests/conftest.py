"""Test set-up. Tests use their own graph ('tkg_test') so your real data is never touched.
Database tests are skipped if FalkorDB is not running (docker compose up -d)."""
import os

os.environ["TKG_GRAPH"] = "tkg_test"
os.environ.pop("OPENROUTER_API_KEY", None)       # tests never call a real model
os.environ["LLM_MODELS"] = "model-a,model-b"

import pytest                                    # noqa: E402

from src.tkg.db import db_up, delete_graph, default_graph_name   # noqa: E402
from src.tkg.build import load_meetings                          # noqa: E402
from src.tkg.parser import load_transcripts                      # noqa: E402

needs_db = pytest.mark.skipif(not db_up(), reason="FalkorDB is not running (docker compose up -d)")


@pytest.fixture(scope="session")
def sample_graph():
    """The three sample meetings, loaded into the test graph."""
    if not db_up():
        pytest.skip("FalkorDB is not running")
    delete_graph(default_graph_name())
    load_meetings(load_transcripts(), embed=False)
    yield default_graph_name()
    delete_graph(default_graph_name())
