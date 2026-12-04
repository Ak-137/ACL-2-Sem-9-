"""Step 2.5 check: scripted conversations through retrieval/dialogue.turn() for both intent methods.

Each turn lists what must come out: the kind of reply, the intent, the query and the entities (as refs). Covers the
brief's follow-ups ("And in 2020?", "What about Norris?"), follow-ups that ask something new (D53), pronouns, an
out-of-scope message in the middle (must not clear the cache), a race moved to a new year, and a clarifying
question answered by the user.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_dialogue.py [rules|llm|both]
"""
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from dotenv import load_dotenv                                           # noqa: E402
from neo4j import GraphDatabase                                          # noqa: E402

from check_templates import resolve                                      # noqa: E402
from retrieval.dialogue import Session, turn                             # noqa: E402
from retrieval.entities import load_lexicons                             # noqa: E402
from retrieval.query_selector import make_llm                            # noqa: E402

ABU_DHABI_21, ABU_DHABI_19 = (2021, "Abu Dhabi Grand Prix"), (2019, "Abu Dhabi Grand Prix")
CONVERSATIONS = {
    "brief follow-ups + new questions with old names": [
        ("How many wins did Leclerc get in 2022?", "answer", "driver_performance", "wins", {"driver": "leclerc", "season": 2022}),
        ("And in 2020?", "answer", "driver_performance", "wins", {"driver": "leclerc", "season": 2020}),
        ("What about Norris?", "answer", "driver_performance", "wins", {"driver": "norris", "season": 2020}),
        ("And how many podiums?", "answer", "driver_performance", "podiums", {"driver": "norris", "season": 2020}),
        ("What about his pole positions?", "answer", "qualifying_grid", "poles_count", {"driver": "norris", "season": 2020}),
        ("Who won the 2021 Abu Dhabi Grand Prix?", "answer", "race_facts", "winner", {"race": ABU_DHABI_21}),
        ("Who was on the podium?", "answer", "race_facts", "podium", {"race": ABU_DHABI_21}),
        ("And in 2019?", "answer", "race_facts", "podium", {"race": ABU_DHABI_19}),
        ("What is the capital of France?", "out_of_scope", None, None, None),
        ("Who won it?", "answer", "race_facts", "winner", {"race": ABU_DHABI_19}),
    ],
    "clarifying question": [
        ("How many wins did Schumacher have in 2004?", "clarify", None, None, None),
        ("Michael", "answer", "driver_performance", "wins", {"driver": "michael_schumacher", "season": 2004}),
        ("What about Ralf Schumacher?", "answer", "driver_performance", "wins", {"driver": "ralf_schumacher", "season": 2004}),
    ],
}


def main():
    load_dotenv(M3 / ".env")
    methods = {"both": ["rules", "llm"]}.get(sys.argv[1] if len(sys.argv) > 1 else "both", [sys.argv[-1]])
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    llm = make_llm("openai/gpt-oss-120b")
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as db:
        lex = load_lexicons(db)
        for method in methods:
            ok = total = 0
            print(f"##### method: {method}")
            for name, turns in CONVERSATIONS.items():
                print(f"=== {name}")
                session = Session()
                for text, kind, intent, query, refs in turns:
                    out = turn(text, session, lex, method, llm)
                    expected = resolve(db, refs) if refs else {}
                    good = out["kind"] == kind and (kind != "answer" or (out["intent"] == intent and out["query"] == query
                                                                         and out["entities"] == expected))
                    ok += good
                    total += 1
                    print(f"  [{'OK' if good else 'FAIL'}] {text}\n        -> {out['kind']} {out['intent']}.{out['query']} "
                          f"{out['entities']}{' (follow-up)' if out['follow_up'] else ''}{' | ' + str(out['ask']) if out['ask'] else ''}")
                    if not good:
                        print(f"        expected {kind} {intent}.{query} {expected}\n        trace: {out['trace']}")
            print(f"  {method}: {ok}/{total} turns right\n")
    driver.close()


if __name__ == "__main__":
    main()
