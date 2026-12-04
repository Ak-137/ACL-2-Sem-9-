"""One chat turn from message to (intent, query, entities) - step 2.5: follow-ups and the entity cache.

Decisions: D15 (follow-ups), D52 (follow-up signal), D53 (follow-ups that ask something new), D14 (ask when a name
is ambiguous), D11/D47 (the two intent methods), D8 (LLM query selector).

  1. A reply to a clarifying question ("Michael") completes the question that was waiting for it.
  2. Entities are extracted; an ambiguous name -> clarifying question (the question waits in the session).
  3. The intent: method "rules" (retrieval/intent_rules.py) or "llm" (retrieval/intent_llm.py, with the previous
     question as context).
  4. Follow-up (D15, D52): no intent word (rules) / follow_up (LLM) + a name, year or pronoun + a cached intent
     -> keep the cached intent and query, replace only the named slots. A new year replaces every year slot; a
     cached race moves to the same circuit in the new year.
  5. Otherwise the LLM picks the query inside the intent. If the message names nothing or refers back ("his", "it",
     "there") or opens like a follow-up ("And ...", "What about ..."), the query's missing slots come from the
     cache (D53).
  6. Out of scope never changes the cache. Missing required slots -> the app asks for them (D31).
"""
import re
from dataclasses import dataclass, field

from retrieval.entities import clarifying_question, extract, normalize, resolve_choice
from retrieval.intent_llm import FOLLOW_UP, build_system, classify_llm
from retrieval.intent_rules import classify
from retrieval.intents import INTENTS
from retrieval.query_selector import choose_query
from retrieval.templates import missing_slots

REFERS = re.compile(r"\b(he|him|his|she|her|hers|they|them|their|it|its|there|that race|that season|same)\b")
OPENER = re.compile(r"^\s*(and|what about|how about|what of|same for|also)\b")     # "And in 2020?", "What about Norris?"
YEAR_SLOTS = ("season", "year_from", "year_to")
NAME_SLOTS = ("driver", "driver2", "constructor", "circuit", "race", "nationality")


@dataclass
class Session:
    intent: str | None = None            # cache of the last answered question
    query: str | None = None
    entities: dict = field(default_factory=dict)
    question: str | None = None          # the last message that asked something (context for the LLM classifier)
    pending: dict | None = None          # a question waiting for the answer to a clarifying question
    _system: str | None = None

    def system(self):
        if self._system is None:
            self._system = build_system()
        return self._system


def replace_slots(old, new, lex):
    """Cached entities with the newly named slots replacing theirs (D15)."""
    merged = dict(old)
    if any(slot in new for slot in YEAR_SLOTS):
        for slot in YEAR_SLOTS:
            merged.pop(slot, None)
    merged.update(new)
    if "race" in old and "race" not in new and ("season" in new or "circuit" in new):
        year = new.get("season", lex["race_year"][old["race"]])
        circuit = new.get("circuit", lex["race_circuit"][old["race"]])
        races = lex["races_at"].get((year, circuit), [])
        if len(races) == 1:
            merged["race"] = races[0]
        else:
            merged.pop("race")                              # none or two races there that year: ask (missing slot)
    return merged


def keep_query_slots(intent, query_id, entities):
    spec = INTENTS[intent]["queries"].get(query_id, {"required": [], "optional": []})
    wanted = set(spec["required"]) | set(spec["optional"])
    if wanted & set(YEAR_SLOTS):
        wanted |= set(YEAR_SLOTS)
    return {slot: value for slot, value in entities.items() if slot in wanted}


def turn(text, session, lex, method, llm):
    """Returns {"kind": answer | clarify | missing | rephrase | out_of_scope | api_error, "intent", "query",
    "entities", "ask", "follow_up", "trace"}. Updates the session."""
    if session.pending:
        pending, session.pending = session.pending, None
        chosen = resolve_choice(text, pending["slot"], pending["ids"], lex)
        if chosen is not None:
            extracted = pending["extracted"]
            extracted["entities"][pending["slot"]] = chosen
            extracted["ambiguous"].pop(pending["slot"])
            return _route(pending["question"], extracted, session, lex, method, llm)
    return _route(text, extract(text, lex), session, lex, method, llm)


def _route(text, extracted, session, lex, method, llm):
    result = {"intent": None, "query": None, "entities": {}, "ask": None, "follow_up": False, "trace": []}
    if extracted["ambiguous"]:
        slot, ask = clarifying_question(extracted["ambiguous"], lex)
        session.pending = {"question": text, "slot": slot, "ids": extracted["ambiguous"][slot], "extracted": extracted}
        return {**result, "kind": "clarify", "ask": ask}
    new = dict(extracted["entities"])
    refers = bool(REFERS.search(normalize(text))) or bool(OPENER.search(normalize(text)))
    cached = session.intent is not None
    names_new = any(slot in new for slot in NAME_SLOTS)

    try:
        if method == "rules":
            r = classify(text, extracted)
            result["trace"].append(f"rules: {r['intent']} cue={r['cue']} {r['fired']}")
            follow = cached and not r["cue"] and bool(new or refers)
            intent = r["intent"]
            if cached and not follow and (intent is None or refers):       # D53: borrow the cached names
                r2 = classify(text, {"entities": {**session.entities, **new}, "ambiguous": {}})
                result["trace"].append(f"rules with cached names: {r2['intent']} {r2['fired']}")
                intent = r2["intent"] or intent
        else:
            r = classify_llm(llm, text, session.system(), previous=session.question if cached else None)
            result["trace"].append(f"llm: {r['reply']!r}")
            follow = cached and r["intent"] == FOLLOW_UP and bool(new or refers)
            intent = None if r["intent"] == FOLLOW_UP else r["intent"]
        if follow:
            intent, query_id = session.intent, session.query
            entities = keep_query_slots(intent, query_id, replace_slots(session.entities, new, lex))
        else:
            if intent is None:
                return {**result, "kind": "rephrase"}
            if intent == "out_of_scope":
                return {**result, "kind": "out_of_scope", "intent": intent}
            q = choose_query(llm, intent, text, previous=session.question if cached else None)
            result["trace"].append(f"query selector: {q['reply']!r}")
            query_id = q["query"]
            if query_id is None:
                return {**result, "kind": "rephrase", "intent": intent}
            entities = new
            if cached and (refers or not names_new):                       # D53: missing slots from the cache
                entities = replace_slots(session.entities, new, lex)
            entities = keep_query_slots(intent, query_id, entities)
    except Exception as error:                                             # Groq unreachable, rate limit after retries
        return {**result, "kind": "api_error", "trace": result["trace"] + [repr(error)]}

    result.update(intent=intent, query=query_id, entities=entities, follow_up=follow)
    missing = missing_slots(intent, query_id, entities)
    if missing:
        return {**result, "kind": "missing", "ask": missing}
    session.intent, session.query, session.entities = intent, query_id, entities
    if not follow:
        session.question = text
    return {**result, "kind": "answer"}
