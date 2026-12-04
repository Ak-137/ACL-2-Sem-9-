"""Method 2 intent classifier (step 2.4, decisions D11, D45, D46): a language model reads the question and returns one
intent label.

The prompt gives the 11 labels with a one-line description each and our 44 evaluation questions as example phrasings
(D46; the labelled set is never shown). Two extra replies are allowed:
  FOLLOW_UP  the message has no question of its own ("And in 2020?", "What about Norris?"): the follow-up logic (D15)
             keeps the cached intent and replaces only the named slots
  UNSURE     the model cannot tell which label fits
UNSURE, or anything that is not exactly a label, is never guessed: the assistant asks the user to rephrase.
In a conversation the previous question is given as context (D53), so "What about his pole positions?" can be
classified as qualifying_grid; single questions (the labelled set) get no context.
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
- follow_up: the message asks nothing new and only changes a name, year or place of the previous question
  (e.g. "And in 2020?", "What about Norris?", "At Monza?"). If it asks for something new with the previous names
  ("And how many podiums?", "What about his pole positions?", "Who won it?"), reply with the label of what it asks.
- unsure: you cannot tell which label fits.

Examples:
{examples}

Examples with a previous question:
Previous question: How many points did Ferrari score in 2019? Message: And their wins? -> constructor_performance
Previous question: Who won the 2019 German Grand Prix? Message: Who took pole there? -> qualifying_grid
Previous question: How many podiums did Alonso get in 2013? Message: What about his fastest laps? -> fastest_laps
Previous question: How many podiums did Alonso get in 2013? Message: And in 2014? -> follow_up
Previous question: How many points did Ferrari score in 2019? Message: What about McLaren? -> follow_up

Rules:
- Choose by what is asked, not by the names in the message.
- follow_up only when the message names no new statistic or fact (no "podiums", "wins", "pole", "winner" ...).
- When a previous question is given, the message may refer to it ("he", "it", "there"); use it only to understand
  the message.
- Questions about Formula 1 that the graph cannot answer (sprint races, tyres, weather, salaries, lap-by-lap data) and
  questions that are not about Formula 1 are out_of_scope.
- Reply with the label only."""


def build_system():
    labels = "\n".join(f"- {intent}: {spec['description']}" for intent, spec in INTENTS.items())
    examples = "\n".join(f"{question} -> {intent}" for intent, spec in INTENTS.items() for question, _ in spec["examples"])
    return SYSTEM.format(labels=labels, examples=examples)


def classify_llm(llm, question, system=None, previous=None):
    """Returns {"intent": a label, "follow_up" or None (= ask to rephrase), "reply", "seconds", "tokens_in", "tokens_out"}."""
    start = time.time()
    text = question if not previous else f"Previous question: {previous}\nMessage: {question}"
    message = llm.invoke([SystemMessage(system or build_system()), HumanMessage(text)])
    reply = message.content.strip()
    cleaned = reply.strip("`'\". \n").lower()
    usage = message.usage_metadata or {}
    if cleaned in INTENTS or cleaned == FOLLOW_UP:
        intent = cleaned
    else:                                                   # "unsure" or not a label -> please rephrase
        intent = None
    return {"intent": intent, "reply": reply, "seconds": time.time() - start,
            "tokens_in": usage.get("input_tokens", 0), "tokens_out": usage.get("output_tokens", 0)}
