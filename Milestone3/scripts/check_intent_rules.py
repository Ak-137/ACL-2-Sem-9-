"""Step 2.3 check: the rule-based intent classifier (method 1) before the labelled set exists.

Three question sets, none of them the labelled set (that one is written separately, D16):
  examples     the 44 evaluation questions: the rules were written from them, so this is only a sanity check
  paraphrases  the 6 query-selector paraphrases (written earlier, before the rules)
  stress       22 questions written by Claude AFTER the rules, phrased to break them (biased, but shows brittleness)
Three variants: rules + entities, tie -> rephrase instead of the fixed order, keywords only (no entity points).

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_intent_rules.py
"""
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from neo4j import GraphDatabase                                          # noqa: E402

from check_query_selector import NONE_CASES, PARAPHRASES                 # noqa: E402
from retrieval.entities import extract, load_lexicons                    # noqa: E402
from retrieval.intent_rules import classify                              # noqa: E402
from retrieval.intents import INTENTS                                    # noqa: E402

STRESS = [
    ("driver_performance", "Did Alonso win anything in 2013?"),
    ("driver_performance", "Show me how Sainz did at Monaco."),
    ("constructor_performance", "How many victories did Mercedes have in 2016?"),
    ("constructor_performance", "How often did Haas cars break down in 2019?"),
    ("head_to_head", "Leclerc vs Sainz in 2022: who came out on top?"),
    ("head_to_head", "Compare Russell and Hamilton at Mercedes in 2023."),
    ("race_facts", "Which drivers finished in the top three at the 2022 Italian Grand Prix?"),
    ("race_facts", "In which city is the Interlagos track?"),
    ("qualifying_grid", "Who started first at the 2019 Brazilian Grand Prix?"),
    ("qualifying_grid", "How many times was Leclerc fastest in qualifying in 2022?"),
    ("pit_stops", "What was the quickest stop in the 2022 Dutch Grand Prix?"),
    ("pit_stops", "How many times did Norris pit at the 2023 British Grand Prix?"),
    ("season_history", "Who topped the points table in 2016?"),
    ("season_history", "Which British drivers competed in 2023?"),
    ("fastest_laps", "Who had the quickest lap at the 2022 Japanese Grand Prix?"),
    ("fastest_laps", "Which driver set the most fastest laps in 2019?"),
    ("driver_profile", "What nationality is Oscar Piastri?"),
    ("driver_profile", "When did Fernando Alonso first race in Formula 1?"),
    ("out_of_scope", "What engine does McLaren use?"),
    ("out_of_scope", "What is the capital of Japan?"),
    ("predict_podium", "Can Russell reach the podium at the 2024 Austrian Grand Prix?"),
    ("predict_podium", "Is Sainz going to finish top three in Singapore 2023?"),
]

FOLLOW_UPS = ["And in 2020?", "What about Norris?", "2021?", "How about at Monza?", "And Ferrari?", "What about him in 2019?"]


def main():
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as session:
        lex = load_lexicons(session)
    driver.close()
    sets = {"examples": [(intent, q) for intent, spec in INTENTS.items() for q, _ in spec["examples"]],
            "paraphrases": [(intent, q) for intent, q, _ in PARAPHRASES],
            "stress": STRESS}
    for name, cases in sets.items():
        right = {"rules + entities": 0, "tie -> rephrase": 0, "keywords only": 0}
        ties = 0
        print(f"=== {name} ({len(cases)})")
        for truth, question in cases:
            ents = extract(question, lex)
            main_result = classify(question, ents)
            keywords = classify(question, ents, use_entities=False)
            right["rules + entities"] += main_result["intent"] == truth
            right["tie -> rephrase"] += main_result["intent"] == truth and not main_result.get("tie")
            right["keywords only"] += keywords["intent"] == truth
            ties += bool(main_result.get("tie"))
            if main_result["intent"] != truth or main_result.get("tie"):
                label = "TIE  " if main_result["intent"] == truth else "WRONG"
                print(f"  [{label}] {question}\n          truth {truth} | got {main_result['intent'] or 'rephrase'}"
                      f" | tie {main_result.get('tie')} | {'; '.join(main_result['fired']) or 'nothing fired'}")
        print("  " + " | ".join(f"{k} {v}/{len(cases)}" for k, v in right.items()) + f" | ties {ties}")
    print("=== follow-ups: no intent word -> cue False (the follow-up logic, D15, keeps the cached intent)")
    for question in FOLLOW_UPS:
        result = classify(question, extract(question, lex))
        print(f"  [{'OK' if not result['cue'] else 'CUE'}] {question} -> cue {result['cue']} | {result['intent'] or 'rephrase'}")
    print("=== query-selector NONE questions (intent label for information only)")
    for truth, question, _ in NONE_CASES:
        result = classify(question, extract(question, lex))
        print(f"  {question} -> {result['intent'] or 'rephrase'} (selector test filed it under {truth})")


if __name__ == "__main__":
    main()
