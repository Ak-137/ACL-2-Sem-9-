"""Phase 2 check of the entity extractor (steps 2.1-2.2, D14).

1. Our 44 questions: the extracted IDs vs the ones written by hand (scripts/check_templates.py + the 4 prediction
   questions below): OK, AMBIGUOUS (the assistant would ask), MISSING or WRONG; plus any EXTRA driver or team found
   that the question does not name (a false match).
2. Misspelt names: each must resolve to the right ID, and no typo match may appear in the 44 questions or the
   query-selector paraphrases / NONE questions.
3. Clarifications: an ambiguous name produces a question with the candidates, and the reply picks one.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_entities.py
"""
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from neo4j import GraphDatabase                                          # noqa: E402

from check_query_selector import NONE_CASES, PARAPHRASES                 # noqa: E402
from check_templates import EXAMPLE_ENTITIES, resolve                    # noqa: E402
from retrieval.entities import clarifying_question, extract, load_lexicons, resolve_choice   # noqa: E402
from retrieval.intents import INTENTS                                    # noqa: E402

PREDICT_ENTITIES = {
    "Predict Norris at the 2024 Miami Grand Prix.": {"driver": "norris", "race": (2024, "Miami Grand Prix")},
    "Will Leclerc finish on the podium at Monza in 2024 if he starts from 4th?": {"driver": "leclerc", "race": (2024, "Italian Grand Prix")},
    "What are Piastri's chances of a podium on his debut at the 2023 Bahrain Grand Prix?": {"driver": "piastri", "race": (2023, "Bahrain Grand Prix")},
    "Would Alonso get a podium at the 2023 Bahrain Grand Prix starting 5th, 0.4% off the fastest Q1 time?": {"driver": "alonso", "race": (2023, "Bahrain Grand Prix")},
}
OUT_OF_SCOPE_ENTITIES = {      # out of scope, but the names are real: extracting them is right (the cache may use them)
    "Which tyre compounds did Verstappen use at Monaco in 2023?": {"driver": "max_verstappen", "circuit": "monaco", "race": (2023, "Monaco Grand Prix")},
    "How much does Lewis Hamilton earn per year?": {"driver": "hamilton"},
}
TYPO_CASES = [
    ("How many wins did Hamiltn have in 2019?", {"driver": "hamilton"}),
    ("Verstapen pole positions in 2023", {"driver": "max_verstappen"}),
    ("How many podiums did Leclrec get in 2022?", {"driver": "leclerc"}),
    ("How many seasons did Raikonen race?", {"driver": "raikkonen"}),
    ("Who finished ahead more often, Norriss or Ricciardo at McLaren?", {"driver": "norris", "driver2": "ricciardo", "constructor": "mclaren"}),
    ("How many points did Ferari score in 2019?", {"constructor": "ferrari"}),
    ("How many wins did Mclaren get at Monzza?", {"constructor": "mclaren", "circuit": "monza"}),
    ("Who won at Silverstne in 2021?", {"circuit": "silverstone", "race": (2021, "British Grand Prix")}),
]
# (question, reply, expected driver ref or race) -> the clarification must list the candidates and the reply pick one
CLARIFY_CASES = [
    ("Did Schumacher win the 2004 Monaco Grand Prix?", "Michael", "driver", "michael_schumacher"),
    ("List Verstappen's results at Interlagos.", "Max", "driver", "max_verstappen"),
    ("List Verstappen's results at Interlagos.", "the one who raced in 1998", "driver", "verstappen"),
    ("How many wins did Hamilton have at Silverstone before 2020?", "Lewis Hamilton", "driver", "hamilton"),
    ("Who won at Silverstone in 2020?", "the 70th Anniversary one", "race", (2020, "70th Anniversary Grand Prix")),
    ("Who won at the Red Bull Ring in 2021?", "Styrian", "race", (2021, "Styrian Grand Prix")),
]


def compare(expected, got):
    status, notes = "OK", []
    for slot, value in expected.items():
        if got["entities"].get(slot) == value:
            continue
        if slot in got["ambiguous"]:
            status = "AMBIGUOUS" if status == "OK" else status
            notes.append(f"{slot}: {len(got['ambiguous'][slot])} candidates {got['ambiguous'][slot]}")
        elif slot not in got["entities"]:
            status = "MISSING"
            notes.append(f"{slot} not found (expected {value})")
        else:
            status = "WRONG"
            notes.append(f"{slot}: got {got['entities'][slot]}, expected {value}")
    extra = [f"{slot}={got['entities'].get(slot, got['ambiguous'].get(slot))}" for slot in ("driver", "driver2", "constructor")
             if slot not in expected and (slot in got["entities"] or slot in got["ambiguous"])]
    if extra:
        status = "EXTRA" if status == "OK" else status
        notes.append("not in the question: " + ", ".join(extra))
    return status, notes


def main():
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as session:
        lex = load_lexicons(session)
        print(f"name lists: {len(lex['driver'])} driver names, {len(lex['constructor'])} team names, "
              f"{len(lex['circuit'])} circuit names, {len(lex['gp'])} Grand Prix names, {len(lex['nationality'])} nationalities\n")

        print("1. Our 44 questions")
        counts, typo_hits = {}, []
        for intent, spec in INTENTS.items():
            for question, _ in spec["examples"]:
                refs = EXAMPLE_ENTITIES.get(question) or PREDICT_ENTITIES.get(question) or OUT_OF_SCOPE_ENTITIES.get(question) or {}
                got = extract(question, lex)
                typo_hits += [(question, t) for t in got["typos"]]
                status, notes = compare(resolve(session, refs) if refs else {}, got)
                counts[status] = counts.get(status, 0) + 1
                print(f"[{status:<9}] {question}" + (f"   <- {'; '.join(notes)}" if notes else ""))
        print("   " + " | ".join(f"{k} {v}" for k, v in counts.items()))

        print("\n2. Misspelt names")
        ok = 0
        for question, refs in TYPO_CASES:
            got = extract(question, lex)
            status, notes = compare(resolve(session, refs), got)
            ok += status == "OK"
            print(f"[{status:<9}] {question}   typos read as {got['typos']}" + (f"   <- {'; '.join(notes)}" if notes else ""))
        for question in [case[1] for case in PARAPHRASES + NONE_CASES] + [case[0] for case in CLARIFY_CASES]:
            typo_hits += [(question, t) for t in extract(question, lex)["typos"]]
        print(f"   {ok} of {len(TYPO_CASES)} typos resolved | typo matches in correctly spelt questions: {len(typo_hits)} {typo_hits}")

        print("\n3. Clarifications")
        ok = 0
        for question, reply, slot, ref in CLARIFY_CASES:
            got = extract(question, lex)
            asked = clarifying_question(got["ambiguous"], lex)
            expected = resolve(session, {slot: ref})[slot]
            chosen = resolve_choice(reply, asked[0], got["ambiguous"][asked[0]], lex) if asked else None
            good = asked is not None and chosen == expected
            ok += good
            print(f"[{'OK' if good else 'FAIL':<9}] {question}\n            asks: {asked[1] if asked else None}\n"
                  f"            reply '{reply}' -> {chosen} (expected {expected})")
        print(f"   {ok} of {len(CLARIFY_CASES)} clarifications resolved")
    driver.close()


if __name__ == "__main__":
    main()
