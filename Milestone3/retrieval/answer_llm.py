"""The answer layer (Phase 3, steps 3.1-3.2; decisions D18, D19, D21).

3.1 Grounded prompt (D19) = persona + context + task:
  persona  an F1 statistics analyst who answers only from the database result
  context  the question, the intent (with its description), the entities by name, the rows exactly as returned, the
           scope line (the query's own, else the intent's)
  task     the brief's rules: use only the context, quote numbers exactly, say when the result is not enough, state the
           scope of the figures, add no counts, names or facts that are not in the rows
3.2 Model wrappers (D18): allam-2-7b, gpt-oss-20b and qwen3.8-27b through Groq (gpt-oss-120b only routes), with
    latency and token counts. A failed call is never retried on another model: the answer becomes
    "API connection error" + the rows read directly (D21).

No language model is called when there is nothing to word: empty rows -> NO_DATA, out of scope -> OUT_OF_SCOPE.
Few-shot examples (step 3.3, D20) are passed in by the caller; none by default (zero-shot).
"""
import json
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from retrieval.answers import API_ERROR, NO_DATA, direct_reading
from retrieval.intents import INTENTS, scope_line

ANSWER_MODELS = {                       # model id -> extra settings (reasoning models: hide the reasoning)
    "allam-2-7b": {},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
    "qwen/qwen3.8-27b": {"reasoning_format": "hidden"},
}

PERSONA = """You are an F1 statistics analyst. You explain Formula 1 results to fans in clear, plain English, and you
only ever report what the database result in front of you says."""

TASK = """Answer the question using ONLY the database result in the context.
Rules:
- Quote every number exactly as it appears in the result (you may write a share such as 0.8339 as 83.4%).
- Do not add drivers, teams, races, counts or facts that are not in the result, even if you know them.
- If the result does not answer the question fully, say what it does show and that the rest is not in the data.
- End with one short sentence stating the scope of the figures, taken from the scope line.
- Keep it short: one to three sentences, or a short list when the result is a list."""


def make_answer_llm(model, retries=2):
    """Few retries in the app (the user waits; a failure shows the rows); more in evaluation scripts (rate limits)."""
    return ChatGroq(model=model, temperature=0, max_tokens=1024, max_retries=retries, **ANSWER_MODELS.get(model, {}))


def build_context(question, intent, query_id, entity_names, rows):
    spec = INTENTS[intent]
    named = "; ".join(f"{slot}: {name}" for slot, name in entity_names.items()) or "none"
    result = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    total = next((v for k, v in rows[0].items() if k.startswith("total_")), None) if rows else None
    count = f"{len(rows)} row(s)" + (f" shown of {total} in total" if total and total > len(rows) else "")
    return (f"Question: {question}\n"
            f"Intent: {intent} ({spec['description']})\n"
            f"Query: {query_id} ({spec['queries'][query_id]['description']})\n"
            f"Entities: {named}\n"
            f"Database result ({count}, one JSON object per row):\n{result}\n"
            f"Scope: {scope_line(intent, query_id)}")


def build_messages(question, intent, query_id, entity_names, rows, examples=()):
    """examples: [(context, answer)] worked examples for few-shot (step 3.3); empty = zero-shot."""
    messages = [SystemMessage(f"{PERSONA}\n\n{TASK}")]
    for context, answer in examples:
        messages += [HumanMessage(context), AIMessage(answer)]
    messages.append(HumanMessage(build_context(question, intent, query_id, entity_names, rows)))
    return messages


def answer(llm, model, question, intent, query_id, entity_names, rows, examples=()):
    """Returns {"answer", "model", "ok", "seconds", "tokens_in", "tokens_out", "prompt", "error"}."""
    if not rows:
        return {"answer": NO_DATA, "model": model, "ok": True, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0,
                "prompt": None, "error": None}
    messages = build_messages(question, intent, query_id, entity_names, rows, examples)
    prompt = [{"role": m.type, "content": m.content} for m in messages]
    start = time.time()
    try:
        message = llm.invoke(messages)
    except Exception as error:                                   # unreachable, rate limit after retries, bad key
        return {"answer": f"{API_ERROR}\n\n{direct_reading(intent, query_id, rows)}", "model": model, "ok": False,
                "seconds": time.time() - start, "tokens_in": 0, "tokens_out": 0, "prompt": prompt, "error": repr(error)}
    usage = message.usage_metadata or {}
    return {"answer": message.content.strip(), "model": model, "ok": True, "seconds": time.time() - start,
            "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0), "prompt": prompt,
            "error": None}
