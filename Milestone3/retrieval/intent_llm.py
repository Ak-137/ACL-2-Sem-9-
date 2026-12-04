"""Method 2 intent classifier (step 2.4, decisions D11, D45, D46): a language model reads the question and returns one
intent label.

The prompt gives the 11 labels with a one-line description each and our 44 evaluation questions as example phrasings
(D46; the labelled set is never shown). Two extra replies are allowed:
  FOLLOW_UP  the message has no question of its own ("And in 2020?", "What about Norris?"): the follow-up logic (D15)
             keeps the cached intent and replaces only the named slots
  UNSURE     the model cannot tell which label fits
UNSURE, or anything that is not exactly a label, is never guessed: the assistant asks the user to rephrase.
"""
import time

from langchain_core.messages import HumanMessage, SystemMessage

from retrieval.intents import INTENTS
from retrieval.query_selector import make_llm  # noqa: F401  (same Groq client and model settings)

FOLLOW_UP, UNSURE = "follow_up", "unsure"

SYSTEM = """You classify messages sent to a Formula 1 statistics assistant (a knowledge graph of races 1950-2024).
Reply with exactly ONE label from the list, in lower case, and nothing else.

Labels:
{labels}
- follow_up: the message has no question of its own and only changes a name, year or place of the previous question
  (e.g. "And in 2020?", "What about Norris?", "At Monza?").
- unsure: you cannot tell which label fits.

Examples:
{examples}

Rules:
- Choose by what is asked, not by the names in the message.
- Questions about Formula 1 that the graph cannot answer (sprint races, tyres, weather, salaries, lap-by-lap data) and
  questions that are not about Formula 1 are out_of_scope.
- Reply with the label only."""


def build_system():
    labels = "\n".join(f"- {intent}: {spec['description']}" for intent, spec in INTENTS.items())
    examples = "\n".join(f"{question} -> {intent}" for intent, spec in INTENTS.items() for question, _ in spec["examples"])
    return SYSTEM.format(labels=labels, examples=examples)


def classify_llm(llm, question, system=None):
    """Returns {"intent": a label, "follow_up" or None (= ask to rephrase), "reply", "seconds", "tokens_in", "tokens_out"}."""
    start = time.time()
    message = llm.invoke([SystemMessage(system or build_system()), HumanMessage(question)])
    reply = message.content.strip()
    cleaned = reply.strip("`'\". \n").lower()
    usage = message.usage_metadata or {}
    if cleaned in INTENTS or cleaned == FOLLOW_UP:
        intent = cleaned
    else:                                                   # "unsure" or not a label -> please rephrase
        intent = None
    return {"intent": intent, "reply": reply, "seconds": time.time() - start,
            "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0)}
