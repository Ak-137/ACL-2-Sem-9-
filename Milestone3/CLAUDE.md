# CLAUDE.md — Graph-RAG F1 Assistant (CSEN 903, Milestone 3)

**Always read `claude outputs/PROJECT_CONTEXT.md` before working.** It holds the brief, the plan, decisions D0–D35,
the checklist and the progress log. After every finished step or decision, update its §6 (decisions), §7 (checklist)
and §9 (progress log), and tell the user so the team tracker can be updated too.

## Hard rules (from the brief)
- Never rename or remove any label or relationship of the Milestone 2 schema; never extend the graph. Data that is not
  in the graph (e.g. standings) comes from the Milestone 1 CSVs with the Milestone 1 leakage rules.
- The language model never writes Cypher. Retrieval = parameterised templates; user text is never concatenated into
  Cypher; parameters are resolved IDs and years. Every template ends with LIMIT or an aggregation.
- No rows → "the knowledge graph has no data for that question"; the language model never fills the gap.
- Never retrain the podium model in the app: load `models/podium_model.joblib`; threshold 0.287.
- API keys and passwords live only in `.env` and `config.txt` (both git-ignored). Never print or commit them.
- A failed LLM call shows only "API connection error" and falls back to a direct reading of the rows.
- Explanations never present a feature contribution as a cause of a podium.

## Working agreement
- Work one step at a time from the plan; check the decisions first and ask before changing an agreed one.
- Code must be clear and student-level: every team member must be able to explain how a question flows through the
  whole pipeline.
- Work on branch `Milestone3`. Commit after each step with a clear message; push when the user asks.

## Environment
- Python 3.12 venv in `.venv/` (from this folder): `py -3.12 -m venv .venv`, then
  `.venv\Scripts\python -m pip install -r requirements.txt`.
- Neo4j Desktop, local instance at `neo4j://localhost:7687`; build the graph with `scripts/build_graph.py`.
- Check the whole setup with `scripts/check_setup.py`.
