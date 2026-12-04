"""Phase 2 check: does the entity extractor find the entities of our 44 questions?

For each question it compares the extracted IDs with the ones written by hand (scripts/check_templates.py, plus the 4
prediction questions below), and reports: OK, AMBIGUOUS (a name matches more than one driver even after the years,
so the assistant would ask), MISSING (not found) or WRONG.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_entities.py
"""
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from neo4j import GraphDatabase                                          # noqa: E402

from check_templates import EXAMPLE_ENTITIES, resolve                    # noqa: E402
from retrieval.entities import extract, load_lexicons                    # noqa: E402
from retrieval.intents import INTENTS                                    # noqa: E402

PREDICT_ENTITIES = {
    "Predict Norris at the 2024 Miami Grand Prix.": {"driver": "norris", "race": (2024, "Miami Grand Prix")},
    "Will Leclerc finish on the podium at Monza in 2024 if he starts from 4th?": {"driver": "leclerc", "race": (2024, "Italian Grand Prix")},
    "What are Piastri's chances of a podium on his debut at the 2023 Bahrain Grand Prix?": {"driver": "piastri", "race": (2023, "Bahrain Grand Prix")},
    "Would Alonso get a podium at the 2023 Bahrain Grand Prix starting 5th, 0.4% off the fastest Q1 time?": {"driver": "alonso", "race": (2023, "Bahrain Grand Prix")},
}


def main():
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    counts = {"OK": 0, "AMBIGUOUS": 0, "MISSING": 0, "WRONG": 0}
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as session:
        lex = load_lexicons(session)
        print(f"name lists: {len(lex['driver'])} driver names, {len(lex['constructor'])} team names, "
              f"{len(lex['circuit'])} circuit names, {len(lex['gp'])} Grand Prix names, {len(lex['nationality'])} nationalities")
        for intent, spec in INTENTS.items():
            for question, _ in spec["examples"]:
                refs = EXAMPLE_ENTITIES.get(question) or PREDICT_ENTITIES.get(question)
                if refs is None:
                    continue                                             # out_of_scope: nothing to extract
                expected = resolve(session, refs)
                got = extract(question, lex)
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
                counts[status] += 1
                print(f"[{status:<9}] {question}" + (f"   <- {'; '.join(notes)}" if notes else ""))
    driver.close()
    total = sum(counts.values())
    print(f"\n{counts['OK']} of {total} questions fully extracted | ambiguous {counts['AMBIGUOUS']} | "
          f"missing {counts['MISSING']} | wrong {counts['WRONG']}")


if __name__ == "__main__":
    main()
