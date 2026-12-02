# Temporal Knowledge Graph over Meeting Transcripts

Turns meeting transcripts into a time-aware knowledge graph, so you can ask
**any question in plain language**, such as *"how did this candidate's status change
between rounds?"* or *"which teams raised the same concern?"*, and get answers that
always point back to the meeting and date they came from.

> All data in this repository is made up and anonymised (people appear only as
> `Person_001`, `Candidate_01`, and so on).

> **Status:** the graph database is now FalkorDB and questions are answered by an LLM that
> chooses which tools to run. Recording upload is built too, with one known gap: speaker
> separation (see [Using your own recording](#using-your-own-recording)).

## What changed in this version

| Area | Before | Now |
|---|---|---|
| Graph database | Neo4j | FalkorDB (one graph per upload) |
| Questions | Fixed list of 8 | Any free-form question |
| Choosing what to run | User picks a question from a menu | LLM chooses the tools and graph queries |
| Input | Sample transcripts only | Sample transcripts plus a user's own uploaded recording or transcript |
| LLM | Claude Desktop through MCP | Free OpenRouter models with tool calling (with fallback), plus MCP |
| Tracing | Langfuse on query functions and MCP tools | Langfuse across the full question-to-answer pipeline |

## What it does

- Reads transcripts (header + speaker lines) and links each speaker to a stable `Person`
- Extracts topics, concerns and status statements from every line
- Stores everything in a graph, with dates on every event
- Keeps status history as time windows (`valid_from` / `valid_to`) and never deletes old facts
- Exposes 8 query functions as tools, each returning the meeting and date as evidence
- **Free-form Q&A:** the user types any question, the LLM decides which tools to
  call, and the answer is written only from what the tools return
- **Own recordings:** the user uploads a recording, it is transcribed, loaded into
  the graph, and can be questioned the same way

## How it works

```mermaid
flowchart LR
    A["Transcript files<br/>data/transcripts"] --> B["parser.py"]
    R["Uploaded recording"] --> S["Speech-to-text<br/>+ speaker labels"]
    S --> B
    B --> C["identity.py<br/>speaker to Person"]
    C --> D["extraction.py<br/>topics, concerns, status"]
    C --> E[("FalkorDB graph")]
    D --> E
    E --> F["embeddings.py<br/>search by meaning"]
    E --> G["queries.py<br/>query tools"]
    F --> G
    G --> I["mcp_server.py<br/>tool interface"]
    Q["Free-form question"] --> L["LLM via OpenRouter<br/>chooses tools"]
    L --> I
    I --> L
    L --> ANS["Answer with meeting,<br/>date and speaker"]
```

Each question is traced in Langfuse, so you can see the LLM calls, the tools chosen and
the time each step took.

![Graph view](docs/graph.png)
![Answer in Claude Desktop](docs/claude-answer.png)
![Tabular View](docs/graph2.png)

## The query tools

The functions that used to be a fixed menu are now the tools the LLM can choose from. They are
defined once in `src/tkg/tools.py` and used by both the built-in LLM and the MCP server.
Four new `list_*` tools (`list_meetings`, `list_people`, `list_candidates`, `list_topics`) let
the LLM look up IDs, because a person typing in plain English does not know `Candidate_01`.

| Function | Answers |
|---|---|
| `search_topics` | Lines closest in meaning to a question |
| `get_person_timeline` | Everything one person said or flagged, across meetings |
| `get_candidate_journey` | Every round for a candidate, with panel and status at that time |
| `compare_meetings` | What changed between two meetings |
| `get_meeting` | Who was there and what was said |
| `find_cross_group_concerns` | Who raised a concern, in which department, when |
| `get_group_activity` | A department's meetings in a date range |
| `resolve_speaker` | Which person a speaker label is, or "needs human check" |

A guarded read-only Cypher tool *(planned)* will cover questions the tools above cannot. It
rejects write commands and applies a row limit and a timeout.

**Grounding rules:** answers use only tool results, every claim carries its meeting, date
and speaker, and if the evidence is missing the system says so instead of guessing.

## Project structure

```
data/transcripts/   sample transcripts (made up)
prototype/          first simple demo (kept for reference)
src/tkg/
  db.py             FalkorDB connection; one graph per upload
  parser.py, identity.py, extraction.py   read transcripts, match speakers, find topics
  graph.py, enrich.py, series.py          write everything into FalkorDB
  queries.py        the graph queries (incl. list_* lookups)
  embeddings.py     search by meaning
  tools.py          the ONE list of tools (LLM + MCP)
  llm.py            OpenRouter client with retry and fallback models
  ask.py            the question -> tools -> grounded answer loop
  ingest.py         upload pipeline (recording or transcript -> its own graph)
  api.py            web API + simple chat page
  mcp_server.py     same tools for Claude Desktop
  tracing.py        Langfuse
scripts/            load_all, compat_report, check_models, benchmark
tests/              tests built from the example questions
run_mcp.py          starts the MCP server
docker-compose.yml  FalkorDB
```

## Run it yourself

You need Python 3.11 or newer and Docker. Full click-by-click steps are in
[SETUP.md](SETUP.md); the short version:

```
python -m venv venv && venv\Scripts\activate      # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
docker compose up -d                               # starts FalkorDB (browser UI: http://localhost:3000)
copy .env.example .env                             # then edit .env (macOS/Linux: cp)
python -m scripts.load_all                         # transcripts -> FalkorDB
python -m scripts.compat_report                    # every query: PASS / FAIL
python -m src.tkg.ask                              # ask in plain English (needs OPENROUTER_API_KEY)
uvicorn src.tkg.api:app --reload                   # chat page + upload at http://localhost:8000
python -m pytest -v
```

The first embeddings run downloads a small language model (about 90 MB). Re-running the
loader is safe (no duplicates); add `--reset` to start from an empty graph.

### Settings

See `.env.example` for every setting. The important ones:

```env
FALKORDB_HOST=localhost
FALKORDB_PORT=6379
OPENROUTER_API_KEY=your_key
LLM_MODELS=nvidia/nemotron-3-super-120b-a12b:free,nvidia/nemotron-3.5-lightning:free,openrouter/free
LANGFUSE_PUBLIC_KEY=your_public_key
LANGFUSE_SECRET_KEY=your_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

`LLM_MODELS` is tried in order, so a rate-limited model falls through to the next. Free
OpenRouter models change often. Before relying on one, check that it supports tool calling
at `openrouter.ai/models?supported_parameters=tools`, then run `python -m scripts.check_models`.

### Optional: use it from Claude Desktop

Add this to your Claude Desktop config file (use your own full paths), then fully quit
and reopen the app:

```json
"mcpServers": {
  "tkg": {
    "command": "C:\\path\\to\\project\\venv\\Scripts\\python.exe",
    "args": ["C:\\path\\to\\project\\run_mcp.py"]
  }
}
```

## Using your own recording

Open the chat page (`uvicorn src.tkg.api:app --reload`, then http://localhost:8000), or call
`POST /upload` and `POST /ask`.

1. Upload an audio/video file or a `.txt` transcript.
2. Audio is transcribed locally with faster-whisper (`pip install faster-whisper`).
3. Topics, concerns and decisions are extracted (keyword version by default; set
   `USE_LLM_EXTRACTION=1` to use the LLM, which sends only text).
4. Everything is written into its own graph, `upload_<id>`, and questions use that graph.

**Known gap: speaker separation.** Whisper only transcribes. `diarise()` in `ingest.py` is a
placeholder that labels everyone `Speaker1`. To tell speakers apart, plug in pyannote.audio
there (needs a free Hugging Face token). Text transcripts with `Speaker1`, `Speaker2` labels work
as they are, and can carry timestamps: `Speaker1 [01:23]: text`.

Each user's upload lives in its own graph; `delete_upload()` and `purge_older_than(days)`
in `ingest.py` implement retention. Some free model hosts may use submitted data for training,
so do not send real recordings or transcripts to them without checking the host's data policy.

## Tracing with Langfuse

Every question function, the database query helper and the MCP tools are traced with
[Langfuse](https://langfuse.com), so you can see which step ran and how long it took. In the
free-form version, one question becomes one trace: the LLM calls, each tool call, the
graph query time, token counts and total time.

![Langfuse trace](docs/langfuse-trace.png)

To switch it on, create a Langfuse project (the free Cloud Hobby plan is enough for the
sample data), then put its keys in `.env` (see [Settings](#settings)).

Without these keys, tracing is off and everything works as before. Use only the made-up
sample data with Langfuse Cloud. For real transcripts, self-host Langfuse instead, so
the text stays on your own servers.

## Roadmap

- [x] Run FalkorDB in Docker and load the existing graph
- [x] Port and test the existing Cypher queries (`python -m scripts.compat_report`)
- [x] Build the tool layer and MCP server on FalkorDB
- [x] Connect an OpenRouter model with tool calling, retry and a fallback model
- [x] Add recording upload and ingestion (speaker separation still a placeholder)
- [x] Extend Langfuse tracing across the whole pipeline
- [ ] Run the evaluation set (decision: keep FalkorDB or go back to Neo4j)

## Limits (what this version does not do)

- **FalkorDB supports a subset of Cypher.** Some Neo4j queries may need rewriting, and
  vendor speed claims are not yet checked on this data.
- **Free OpenRouter models have rate limits** and uneven tool-calling quality, and they can
  disappear from the free list.
- **Keyword extraction is limited.** It knows only the topics and cue words in
  `extraction.py`. For uploads, set `USE_LLM_EXTRACTION=1` to use the LLM extractor, which
  falls back to keywords when the model returns something invalid.
- **Speakers come from each transcript's `PANEL:` line.** Matching speakers across
  meetings by voice or writing style is not built; unclear cases are flagged for a human.
- **Meeting series is guessed from the meeting name** (`HR_Round1`, `HR_Round2` become
  one series). Real data may need a different rule.
- **Search by meaning ranks by topic, not tone.** "Communication was clearer" can match a
  question about communication problems, which is why concerns are read from graph
  links, not from search scores.
- **Small scale.** Similarity is calculated in Python, not in a database vector index.
- **Sample data only.** No real HR data is included or should be added without
  anonymisation and approval.
- **The MCP server is pinned to `mcp<2`**, because the newer major version renamed parts
  of the API.

## Future work

- Claude-based extraction with validated output
- Embedding-based speaker matching for transcripts without a `PANEL:` line
- A vector index for larger collections
- Anonymisation step for real transcripts
- Moving the MCP server to the newer `mcp` 2.x API

## Built from

A high-level design document covering the entities, relationships, time model and
question list. Each module in `src/tkg/` maps to one section of that design.