"""Method 1 intent classifier (step 2.3): hand-written rules, no model.

How it decides:
  1. Not about F1 at all (no F1 word and no driver, team, circuit or race in the question) -> out_of_scope.
  2. Every intent gets points from keyword patterns written from the 44 evaluation questions and the intent
     descriptions (D46), plus points from the entities the extractor found (two drivers -> head_to_head, a team ->
     constructor_performance ...).
  3. The intent with the most points wins. A tie is settled by a fixed order, most specific intent first.
  4. No points at all -> None: the assistant asks the user to rephrase (same rule as the LLM classifier).
"cue" says whether any intent WORD fired (not only names). No cue + a cached intent = a follow-up ("And in 2020?",
"What about Norris?"), handled by the follow-up logic (D15) before this result is used.

classify() also returns the points and the patterns that fired, so every decision can be explained.
"""
import re

from retrieval.entities import normalize

# (pattern, points); patterns run on the lower-case question without accents
PATTERNS = {
    "out_of_scope": [
        (r"\bsprint|\btyres?\b|\btires?\b|\bcompounds?\b|\bsalar(y|ies)\b|\bearns?\b|\bpaid\b|\bnet worth\b|\bweather\b"
         r"|\brain\b|\bwet\b|\bteam principal|\bengines?\b|\bsponsors?|\bpenalt(y|ies)\b|\bovertak\w*|\blap[- ]by[- ]lap"
         r"|\bled the most laps|\blaps led\b|\bsafety car|\bdrs\b|\bfuel\b|\bdriver of the day", 3),
    ],
    "predict_podium": [
        (r"\bpredict\w*|\bchances?\b|\blikely\b|\bprobabilit\w*|\bforecast\w*|\bodds\b", 3),
        (r"\b(will|would|can|could|going to|gonna)\b.*\b(podium|top 3|top three)\b", 3),
    ],
    "pit_stops": [
        (r"\bpit\b|\bpits\b|\bpitted\b|\bpit[- ]?stops?\b|\bpitstops?\b|\bpit lane\b", 3),
        (r"\bstops?\b", 1),
    ],
    "fastest_laps": [
        (r"\b(fastest|quickest) (race )?laps?\b|\blap records?\b|\bquickest over a (single )?lap|\bfastest lap time", 3),
    ],
    "qualifying_grid": [
        (r"\bpoles?\b|\bpole position|\bpole sitter|\bpolesitter", 3),
        (r"\bqualif\w*", 2),
        (r"\bq[123]\b", 2),
        (r"\bgrid\b|\bplaces gained\b|\bgained\b.*\b(places|positions)\b|\bstarting (order|positions?)\b"
         r"|\bstart(ed|s)? (first|on the front row|from the front|at the front)\b|\bfront row\b", 2),
    ],
    "head_to_head": [
        (r"\bteam-?mates?\b|\bout-?qualif\w*|\bahead\b|\bbeat\b|\bversus\b|\bvs\.?\b|\bhead[- ]to[- ]head\b|\bcompar\w*", 1),
    ],
    "season_history": [
        (r"\bchanged teams\b|\bswitch\w* teams\b|\bmoved (to new )?teams\b|\bteam changes\b|\bchanged (their )?team", 3),
        (r"\bmost points\b|\bpoints leader|\bstandings\b|\bchampion(ship)?\b|\btop scorer|\bpoints table\b"
         r"|\btop(ped)? the (table|standings)\b|\bleaderboard\b", 2),
        (r"\bhow many races\b.*\b(season|there|calendar)\b|\bcalendar\b|\bnumber of races\b", 2),
        (r"\b(which|list|all|the) (the )?(\w+ )?drivers\b.*\b(raced|competed|took part|were there|on the grid|drove)", 2),
    ],
    "race_facts": [
        (r"\b(races|grands? prix) (were |was )?(held|hosted|run)\b|\bhosted\b|\bheld at\b", 3),
        (r"\bwhere is\b|\blocated\b|\blocation\b|\bwhich (city|country)\b", 3),
        (r"\bwho won\b|\bwinner\b", 1),
    ],
    "driver_profile": [
        (r"\bborn\b|\bbirth\w*|\bhow old\b|\bage\b|\bdebut\w*|\bfirst (race|start|grand prix)\b|\bnationality\b"
         r"|\bwhere is \w+ from\b|\bwhat country is\b|\bseasons did\b|\bhow many seasons\b|\bcareer (span|length)\b", 3),
    ],
}
METRIC = r"\bwins?\b|\bwon\b|\bvictor\w*|\bpodiums?\b|\brostrum\b|\bpoints?\b|\bstarts?\b|\bstarted\b|\braces?\b" \
         r"|\baverage finish\w*|\bfinishing position|\bresults?\b|\bhow did\b|\bperform\w*"
RELIABILITY = r"\breliab\w*|\bfinish rate\b|\bmechanical\b|\bfailures?\b|\bbreak(s|down|downs)?\b|\bbroke down\b" \
              r"|\bfail(ed)? to (finish|reach)\b|\bdnfs?\b"
F1_WORDS = r"\bf1\b|\bformula (one|1)\b|\bgrand prix\b|\bgp\b|\braces?\b|\bracing\b|\bdrivers?\b|\bteams?\b|\bconstructors?\b" \
           r"|\bcircuits?\b|\btrack\b|\blaps?\b|\bpoles?\b|\bpodiums?\b|\bseasons?\b|\bchampion\w*|\bqualif\w*|\bpits?\b|\bgrid\b|\bpoints\b"
# tie-break: the most specific intent first
ORDER = ["out_of_scope", "predict_podium", "pit_stops", "fastest_laps", "head_to_head", "qualifying_grid", "driver_profile",
         "season_history", "race_facts", "constructor_performance", "driver_performance"]


def classify(question, entities, use_entities=True):
    """question + the extractor's output -> {"intent": label or None (rephrase), "scores": {...}, "fired": [...]}."""
    t = normalize(question)
    found = dict(entities.get("entities", {}))
    named = {slot for slot in ("driver", "driver2", "constructor", "circuit", "race") if slot in found} | \
            {slot for slot in entities.get("ambiguous", {})}
    any_word = any(re.search(p, t) for rules in PATTERNS.values() for p, _ in rules) or re.search(METRIC, t) \
        or re.search(RELIABILITY, t)
    if not named and not re.search(F1_WORDS, t):
        return {"intent": "out_of_scope", "scores": {}, "fired": ["no F1 word and no F1 name"], "cue": bool(any_word)}
    scores, fired = {intent: 0 for intent in ORDER}, []

    def add(intent, points, why):
        scores[intent] += points
        fired.append(f"{intent} +{points} ({why})")

    for intent, rules in PATTERNS.items():
        for pattern, points in rules:
            m = re.search(pattern, t)
            if m:
                add(intent, points, f"'{m.group(0)}'")
    metric = re.search(METRIC, t)
    reliability = re.search(RELIABILITY, t)
    cue = bool(fired or metric or reliability)
    if use_entities:
        drivers = {"driver", "driver2"} & named
        if len(drivers) == 2:
            add("head_to_head", 3, "two drivers")
        if drivers:
            add("driver_performance", 1, "a driver")
            if metric:
                add("driver_performance", 1, f"'{metric.group(0)}'")
        if "constructor" in named and len(drivers) < 2:
            add("constructor_performance", 1, "a team")
            if metric:
                add("constructor_performance", 1, f"'{metric.group(0)}'")
        if reliability and "constructor" in named:
            add("constructor_performance", 3, f"'{reliability.group(0)}'")
        if "race" in named and not drivers:
            if re.search(r"\bwho won\b|\bwinner\b|\bwon the\b", t):
                add("race_facts", 2, "who won + a race")
            if re.search(r"\bpodium\b|\btop (3|three)\b", t):
                add("race_facts", 2, "podium + a race")
    else:                                                    # keywords only (for the comparison in the check script)
        if metric:
            add("driver_performance", 1, f"'{metric.group(0)}'")
        if reliability:
            add("constructor_performance", 3, f"'{reliability.group(0)}'")
    best = max(scores.values())
    if best == 0:
        return {"intent": None, "scores": scores, "fired": fired, "cue": cue}
    top = [intent for intent in ORDER if scores[intent] == best]
    return {"intent": top[0], "scores": {k: v for k, v in scores.items() if v}, "fired": fired,
            "tie": top if len(top) > 1 else None, "cue": cue}
