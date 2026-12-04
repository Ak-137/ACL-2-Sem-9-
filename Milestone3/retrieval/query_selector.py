"""LLM query selector (decision D8, changed 3 Dec): inside the intent chosen by the intent classifier, a language
model reads the question and picks which of the intent's Cypher queries answers it.

The model only picks a query id from the intent's list (retrieval/intents.py); it never writes Cypher. As the brief
asks for the LLM intent classifier, anything that is not exactly one of the ids (including NONE, when no query
answers exactly what is asked) is not guessed: the assistant asks the user to rephrase.

An intent with a single query (predict_podium) needs no call; out_of_scope has no query.
"""
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from retrieval.intents import INTENTS

# Groq chat models this key can use (checked 29 Nov); extra settings hide the reasoning of reasoning models
MODEL_OPTIONS = {
    "allam-2-7b": {},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
    "qwen/qwen3.8-27b": {"reasoning_format": "hidden"},
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
}

SYSTEM = """You route Formula 1 questions to database queries.
The question belongs to the topic "{intent}": {description}
You get the list of queries for this topic, one per line as "id: what it returns".
Pick the ONE query whose result answers exactly what the question asks.
Rules:
- Reply with the query id only, nothing else.
- Names, years and places in the question are filled into the query later; do not choose by them.
- If no query answers exactly what is asked (the question asks for something none of them returns, or adds a
  condition none of them has), reply NONE.
- If a previous question is given, the question may refer to it ("it", "there", "his"); pick the query for what the
  question asks now."""


def make_llm(model):
    return ChatGroq(model=model, temperature=0, max_tokens=512, max_retries=6, **MODEL_OPTIONS.get(model, {}))


def build_messages(intent, question, previous=None):
    spec = INTENTS[intent]
    options = "\n".join(f"- {query_id}: {q['description']}" for query_id, q in spec["queries"].items())
    return [SystemMessage(SYSTEM.format(intent=intent, description=spec["description"])),
            HumanMessage(f"Queries:\n{options}\n\n" + (f"Previous question: {previous}\n" if previous else "")
                         + f"Question: {question}")]


def choose_query(llm, intent, question, previous=None):
    """Returns {"query": a query id, or None = ask the user to rephrase, "reply", "seconds", "tokens_in", "tokens_out"}."""
    queries = INTENTS[intent]["queries"]
    if len(queries) <= 1:                                   # nothing to choose: no call
        return {"query": next(iter(queries), None), "reply": None, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0}
    start = time.time()
    message = llm.invoke(build_messages(intent, question, previous))
    reply = message.content.strip()
    cleaned = reply.strip("`'\". \n")
    usage = message.usage_metadata or {}
    return {"query": cleaned if cleaned in queries else None, "reply": reply, "seconds": time.time() - start,
            "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0)}
