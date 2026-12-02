"""One command: transcripts -> FalkorDB (people, utterances, series, topics, status, vectors).

Usage:  python -m scripts.load_all [--llm] [--no-embed] [--reset]
"""
import argparse

from src.tkg.db import get_graph
from src.tkg.enrich import enrich
from src.tkg.graph import load_into_graph, print_counts
from src.tkg.identity import assign_people
from src.tkg.parser import load_transcripts
from src.tkg.series import group_into_series, write_series

ap = argparse.ArgumentParser()
ap.add_argument("--llm", action="store_true", help="use the LLM for extraction")
ap.add_argument("--no-embed", action="store_true", help="skip search-by-meaning vectors")
ap.add_argument("--reset", action="store_true", help="delete the graph first")
args = ap.parse_args()

if args.reset:
    try:
        get_graph().delete()
        print("Graph deleted.")
    except Exception:
        pass

meetings = load_transcripts()
unresolved = load_into_graph(meetings)
write_series(group_into_series(meetings))
assign_people(meetings)
facts = enrich(meetings, use_llm=args.llm)
if not args.no_embed:
    from src.tkg.embeddings import embed_all
    print("Embedded", embed_all(), "lines")

print("Needs human check:", unresolved)
print("Status history:")
for f in facts:
    print(f"  {f.subject_id}: {f.status} from {f.valid_from} to {f.valid_to or 'now'}")
print_counts()
