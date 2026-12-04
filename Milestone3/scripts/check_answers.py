"""Step 1.3 check: empty results say "no data", and the direct reading (the answer when the LLM call fails) is faithful.

  1. every template is run with entities that match nothing (IDs that do not exist, the year 1900): each must return
     no rows, so the answer is the "no data" message and never a made-up row of zeros;
  2. every example question is answered by direct_reading(): every value of every returned row must appear in the text;
  3. a real zero ("0 wins") is a row, not "no data";
  4. evidence for decision D21: how many different column sets the queries of each intent return.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_answers.py
"""
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from neo4j import GraphDatabase                                          # noqa: E402

from check_templates import EXAMPLE_ENTITIES, REGRESSION_CASES, resolve  # noqa: E402
from retrieval.answers import NO_DATA, direct_reading, show              # noqa: E402
from retrieval.intents import INTENTS                                    # noqa: E402
from retrieval.templates import TEMPLATES, run_template                  # noqa: E402

NOTHING = {"driver": -1, "driver2": -2, "constructor": -1, "circuit": -1, "race": -1, "season": 1900,
           "year_from": 1900, "year_to": 1900, "nationality": "Nowhere"}


def missing_values(text, rows):
    """Values of the rows that do not appear in the text (should be none)."""
    missing = []
    for row in rows:
        for key, value in row.items():
            items = value if isinstance(value, list) else [value]
            missing += [f"{key}={item}" for item in items if show(item) not in text]
    return missing


def main():
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    problems = []
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as session:
        # 1. empty results
        empty_ok = 0
        for (intent, query_id) in TEMPLATES:
            _, _, rows = run_template(session, intent, query_id, NOTHING)
            if rows:
                problems.append(f"{intent}.{query_id}: returned {rows} for entities that match nothing")
            elif direct_reading(intent, query_id, rows) == NO_DATA:
                empty_ok += 1
        print(f"1. empty results: {empty_ok} of {len(TEMPLATES)} templates return no rows -> \"{NO_DATA}\"")

        # 2. direct reading of every example
        cases = [(intent, query_id, question, EXAMPLE_ENTITIES[question]) for intent, spec in INTENTS.items()
                 if spec["queries"] and intent != "predict_podium" for question, query_id in spec["examples"]]
        faithful, shown = 0, 0
        for intent, query_id, question, refs in cases + REGRESSION_CASES:
            _, _, rows = run_template(session, intent, query_id, resolve(session, refs))
            text = direct_reading(intent, query_id, rows)
            missing = missing_values(text, rows)
            faithful += not missing
            if missing:
                problems.append(f"{intent}.{query_id}: values missing from the direct reading: {missing}")
            if question in ("How reliable was Williams between 2014 and 2021?",
                            "Which drivers changed teams between 2022 and 2023?") and shown < 2:
                shown += 1
                print(f"\n   \"{question}\"\n   " + text.replace("\n", "\n   "))
        print(f"\n2. direct reading: {faithful} of {len(cases) + len(REGRESSION_CASES)} answers contain every value "
              f"of every returned row")

        # 3. a real zero is a row, not "no data"
        refs = resolve(session, {"driver": "norris", "circuit": "monaco"})
        _, _, rows = run_template(session, "driver_performance", "wins", refs)
        print(f"\n3. real zero: \"How many wins did Norris have at Monaco?\" -> {direct_reading('driver_performance', 'wins', rows)}")
    driver.close()

    # 4. evidence for D21: different column sets per intent
    print("\n4. different column sets returned by the queries of each intent (one sentence per intent would have to fit all):")
    for intent, spec in INTENTS.items():
        sets = set()
        for query_id in spec["queries"]:
            if (intent, query_id) in TEMPLATES:
                last = TEMPLATES[(intent, query_id)]["cypher"].rsplit("RETURN", 1)[1]
                sets.add(tuple(part.split(" AS ")[-1].split()[0].strip(",") for part in last.split(",") if " AS " in part))
        if sets:
            print(f"   {intent:<24} {len(spec['queries'])} queries -> {len(sets)} different column sets")

    print(f"\n{len(problems)} problems" + ("".join(f"\n   {p}" for p in problems) if problems else ""))


if __name__ == "__main__":
    main()
