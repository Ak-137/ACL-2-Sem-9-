"""Turn logger (step 3.4, decision D23): one JSON line per chat turn in logs/turns.jsonl (git-ignored).

Fields (the brief's list): time, user message, intent, entities (IDs and names), query (template id), Cypher,
parameters, results (rows), and for each model: prompt, answer, model id, latency, input and output tokens.
Plus the reply kind (answer, clarify, rephrase, out_of_scope, missing, api_error) and the intent method.
"""
import json
from datetime import datetime
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parents[1] / "logs" / "turns.jsonl"


def log_turn(message, method, route, cypher=None, params=None, rows=None, entity_names=None, answers=(), path=LOG_FILE):
    """route: the dict from retrieval.dialogue.turn(); answers: the dicts from retrieval.answer_llm.answer()."""
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "message": message,
        "method": method,
        "kind": route.get("kind"),
        "intent": route.get("intent"),
        "entities": route.get("entities"),
        "entity_names": entity_names,
        "query": route.get("query"),
        "follow_up": route.get("follow_up"),
        "cypher": cypher,
        "params": params,
        "rows": rows,
        "answers": [{key: a.get(key) for key in ("model", "answer", "ok", "seconds", "tokens_in", "tokens_out",
                                                 "prompt", "error")} for a in answers],
        "trace": route.get("trace"),
    }
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record
