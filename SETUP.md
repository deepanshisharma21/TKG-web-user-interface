# Setup: step by step

Every step to get the FalkorDB + LLM version running on your own computer.

## 0. What you need installed
- Python 3.11 or newer (`python --version`)
- Docker Desktop (for FalkorDB). No Docker? See "Without Docker" at the bottom.
- A free OpenRouter account and API key: https://openrouter.ai/keys
- Optional: a Langfuse account (free Cloud plan) for tracing

## 1. Get the project
Unzip the folder, then open a terminal in it.

## 2. Python environment
Windows:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
macOS / Linux:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Optional, for audio uploads: `pip install faster-whisper`

## 3. Start FalkorDB
```
docker compose up -d
```
Check it: `python -m src.tkg.db` should print "FalkorDB is connected".
The browser UI is at http://localhost:3000. Your data is kept in a Docker volume, so it
survives restarts. (Test this once: `docker compose restart`, then run step 5's count again.)

## 4. Settings
Copy `.env.example` to `.env` (`copy` on Windows, `cp` on macOS/Linux), then set at least:
```
OPENROUTER_API_KEY=your key
```
Leave the Langfuse lines as they are to keep tracing off.

## 5. Load the sample transcripts
```
python -m scripts.load_all
```
You should see 3 meetings, 5 people, 9 utterances and a status history for Candidate_01.

## 6. Check the queries work on FalkorDB (the compatibility report)
```
python -m scripts.compat_report
```
Every line should say PASS. A FAIL shows which query needs rewriting.

## 7. Check your free models support tool calling
```
python -m scripts.check_models
```
Models that do not call a tool are marked `NO/WRONG TOOL CALL`. Remove them from `LLM_MODELS`
in `.env`. Free models change often, so re-run this when you switch.

## 8. Ask questions in plain English
Terminal:
```
python -m src.tkg.ask
```
Try: "Which teams raised concerns about communication?" or "How did the candidate's status change?"

Web page with upload:
```
uvicorn src.tkg.api:app --reload
```
Open http://localhost:8000.

## 9. Use it from Claude Desktop (optional)
See the README section "Optional: use it from Claude Desktop".

## 10. Turn on Langfuse (optional)
Put your keys in `.env` (LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY). Each question then appears as
one trace with the LLM calls, tool calls and FalkorDB query times.

## 11. Run the tests and the speed check
```
python -m pytest -v
python -m scripts.benchmark
```
Tests use a separate graph (`tkg_test`), so your data is untouched. Run the benchmark on both your
old Neo4j setup and FalkorDB, with the same data, to fill in the decision gate.

## Without Docker (Linux / macOS only)
`pip install falkordblite`, then set `FALKORDB_PATH=./data/falkordb.db` in `.env`.
Everything else is the same.

## Troubleshooting
- "Could not reach FalkorDB": `docker compose ps`; is the container running?
- "Missing OPENROUTER_API_KEY": step 4.
- "All models failed ... 429": free models are rate-limited. Wait a minute or add another model.
- Question returns "the data does not contain it": expected when the evidence is missing.
  Check what exists with `python -m scripts.compat_report`.
- Audio upload says it needs faster-whisper: `pip install faster-whisper`.
