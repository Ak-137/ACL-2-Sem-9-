"""Answers that need no language model (Phase 1, step 1.3).

Fixed messages, worded as the brief asks:
  NO_DATA       the query returned no rows: "the knowledge graph has no data for that question"; the language model is
                never asked to fill the gap
  OUT_OF_SCOPE  the out_of_scope intent: "the assistant does not have the knowledge to answer"
  API_ERROR     a language-model call failed: the interface shows only "API connection error"
  REPHRASE      the intent classifier or the query selector is not sure (not one of the labels / NONE)

direct_reading() is the answer when a language-model call fails (decision D21): the rows exactly as the query returned
them, one line per row, plus the scope line (the query's own, else the intent's: D19). It adds nothing and drops nothing, so it is always faithful.
A row with a 0 in it is a real answer ("0 wins"); only an empty result is "no data".
"""
from retrieval.intents import scope_line

NO_DATA = "The knowledge graph has no data for that question."
OUT_OF_SCOPE = "I don't have the knowledge to answer that question."
API_ERROR = "API connection error"
REPHRASE = "I'm not sure what you're asking. Could you rephrase your question?"


def show(value):
    """A value as text, unchanged: lists joined with commas, missing values as 'none'."""
    if isinstance(value, list):
        return ", ".join(show(v) for v in value) if value else "none"
    return "none" if value is None else str(value)


def direct_reading(intent, query_id, rows):
    """The answer without a language model: every column of every returned row, nothing else."""
    if not rows:
        return NO_DATA
    total = next((value for key, value in rows[0].items() if key.startswith("total_")), None)
    lines = [" · ".join(f"{key.replace('_', ' ')} {show(value)}" for key, value in row.items()
                        if not key.startswith("total_")) for row in rows]
    if len(rows) == 1 and total in (None, 1):
        text = f"From the knowledge graph: {lines[0]}."
    else:
        shown = f"{len(rows)} of {total}" if total is not None and total > len(rows) else f"{len(rows)}"
        text = f"From the knowledge graph ({shown} rows):\n" + "\n".join(f"- {line}" for line in lines)
    scope = scope_line(intent, query_id)
    return f"{text}\nScope: {scope}" if scope else text
