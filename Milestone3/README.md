# Graph-RAG F1 Assistant — CSEN 903 (ACL) Milestone 3

A Streamlit assistant that answers Formula 1 questions from the Milestone 2 knowledge graph (Neo4j) and explains
the Milestone 1 podium model's predictions. The knowledge graph and the podium model supply the facts; the language
model only turns those facts into sentences.

> Status: **Phase 3 in progress** (Phases 1-2 built; the labelled-set evaluation waits for the labelled questions). Done: setup (5 of 5 checks), the 11 intents with their 47 queries (`retrieval/intents.py`), the Cypher templates (`retrieval/templates.py`, every example checked against the raw CSVs) the LLM that picks the query inside an intent (`retrieval/query_selector.py`), the answer messages (`retrieval/answers.py`) the entity extractor (`retrieval/entities.py`) and the two intent classifiers (`retrieval/intent_rules.py`, `retrieval/intent_llm.py`). Sections marked *(to do)* are filled in as the phases are finished.

## Layout

```
Milestone3/
├── retrieval/
│   ├── intents.py            # the 11 intents: their queries (with a one-line description each), slots, scope, examples
│   ├── templates.py          # one parameterised Cypher template per query (+ subgraph queries for list answers)
│   ├── query_selector.py     # the LLM picks which query of the intent answers the question (or NONE -> rephrase)
│   ├── answers.py            # fixed messages (no data, out of scope, API error, rephrase) + direct reading of the rows
│   ├── entities.py           # names + years -> IDs; typo matching; an ambiguous name -> a clarifying question
│   ├── intent_rules.py       # method 1: rule-based intent classifier (keyword patterns + entity points, explainable)
│   ├── intent_llm.py         # method 2: LLM intent classifier (labels + descriptions + the 44 examples; follow_up / unsure)
│   ├── dialogue.py           # one chat turn: clarifications, follow-ups, entity cache, intent -> query -> entities
│   ├── answer_llm.py         # grounded prompt (persona + context + task) and the 3 answer models; failure -> rows read directly
│   ├── few_shot.py           # 3 worked examples for the few-shot prompt (real rows, not our 44 questions)
│   └── turn_log.py           # one JSON line per chat turn in logs/turns.jsonl
├── scripts/
│   ├── export_ms1_model.py   # run once: saves the MS1 model + feature table (already done; outputs are committed)
│   ├── build_graph.py        # builds the Milestone 2 graph in Neo4j (schema unchanged)
│   ├── check_setup.py        # checks secrets, graph, Groq models, saved model, feature table
│   ├── check_templates.py    # runs every example question and compares the answer with the raw CSVs (pandas)
│   ├── check_query_selector.py  # accuracy of the LLM query selector per model
│   ├── check_answers.py      # empty results -> 'no data'; the direct reading contains every returned value
│   ├── check_entities.py     # entities of the 44 questions vs hand-written IDs; typos; clarifications
│   ├── check_intent_rules.py # rule-based classifier on the 44, the paraphrases and a stress set (3 variants)
│   ├── check_intent_llm.py   # LLM classifier on the same validation questions
│   ├── check_dialogue.py     # scripted conversations (follow-ups, pronouns, clarifications) for both methods
│   ├── check_answer_llm.py   # the 3 answer models on our 36 data questions (zero- or few-shot); forced failure
│   └── metrics.py            # correctness, faithfulness, out-of-scope refusal, latency, tokens per model
├── evaluation/
│   ├── LABELLED_SET_GUIDE.md # how the labelled intent set is written (66 questions, independent of the examples)
│   └── labelled_intents.csv  # the labelled intent set (6 per intent)
├── models/podium_model.joblib  # saved MS1 pipeline, features, threshold, SHAP/LIME backgrounds
├── data/feature_table.csv      # leakage-safe pre-race features of every driver-race 2003-2024
├── logs/                       # one JSONL line per chat turn (git-ignored)
├── .env.example                # copy to .env and add your Groq key (never committed)
├── config.example.txt          # copy to config.txt and add your Neo4j password (never committed)
└── requirements.txt
```

## Setup (Windows, Python 3.12)

Run every command from the `Milestone3` folder.

1. **Python environment**
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. **Neo4j and the graph**: install Neo4j Desktop, create and start a local instance, then copy
   `config.example.txt` to `config.txt` and put that instance's password in it. Build the graph (takes a few minutes):
   ```
   .venv\Scripts\python scripts\build_graph.py
   ```
   It must end with `51,113 nodes, 163,510 relationships`.
3. **Groq key**: copy `.env.example` to `.env` and paste your key from https://console.groq.com/keys.
4. **Check everything**:
   ```
   .venv\Scripts\python scripts\check_setup.py
   ```

## Required statements

- **The graph schema is unchanged.** The graph is built by `../Milestone2/Create_kg.py` exactly as submitted for
  Milestone 2; no label, relationship or property was renamed, removed or added.
- **How the pre-race features are computed.** The 18 features come from the Milestone 1 notebook (`../f1_podium.ipynb`)
  with its leakage rules: every value uses only races strictly before the scored race (rolling and expanding values
  are shifted by one race; standings are those after the previous race of the same season). Features that need data
  outside the graph (standings) are computed from the Milestone 1 CSVs, not added to the graph.
  `scripts/export_ms1_model.py` saved them for every driver-race of 2003-2024 in `data/feature_table.csv`. *(details to do)*
- **Which questions are refused.** *(to do)*

## Running the app *(to do)*

## Report *(to do)*
