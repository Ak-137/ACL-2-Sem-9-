"""Check the LLM query selector: does the model pick the right query inside each intent?

Three groups of questions, each given with its (already known) intent:
  examples     the 36 example questions of retrieval/intents.py (intents with more than one query)
  paraphrases  the same kinds of question in other words
  none         questions that add something no query returns: the right answer is NONE (ask to rephrase)

Run from the Milestone3 folder (needs the Groq key in .env):
    .venv\\Scripts\\python scripts\\check_query_selector.py                       # default model
    .venv\\Scripts\\python scripts\\check_query_selector.py openai/gpt-oss-20b allam-2-7b
"""
import json
import sys
import time
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))

from dotenv import load_dotenv                                           # noqa: E402

from retrieval.intents import INTENTS                                    # noqa: E402
from retrieval.query_selector import choose_query, make_llm              # noqa: E402

PARAPHRASES = [
    ("driver_performance", "How often was Leclerc on the rostrum in 2022?", "podiums"),
    ("constructor_performance", "How often did Williams cars fail to reach the finish between 2014 and 2021?", "reliability"),
    ("head_to_head", "Between Vettel and Leclerc in 2019, who was faster in qualifying more often?", "qualifying"),
    ("pit_stops", "How many times did Pérez come into the pits during 2022?", "stop_count"),
    ("season_history", "Which drivers switched teams going from 2020 into 2021?", "team_changes"),
    ("fastest_laps", "Who was quickest over a single lap during the 2021 Abu Dhabi race?", "race_fastest"),
]
NONE_CASES = [
    ("driver_performance", "How many wins did Hamilton get from pole position?", None),
    ("driver_performance", "How many races did Alonso win in the rain?", None),
    ("pit_stops", "Which team had the quickest average pit stop in 2023?", None),
    ("race_facts", "Who led the most laps at the 2021 Monaco Grand Prix?", None),
]


def cases():
    examples = [(intent, question, expected) for intent, spec in INTENTS.items() if len(spec["queries"]) > 1
                for question, expected in spec["examples"]]
    return {"examples": examples, "paraphrases": PARAPHRASES, "none": NONE_CASES}


def run(model):
    llm = make_llm(model)
    results = {}
    for group, items in cases().items():
        results[group] = []
        for intent, question, expected in items:
            try:
                out = choose_query(llm, intent, question)
            except Exception as error:                                   # noqa: BLE001 - count an API failure as a miss
                out = {"query": None, "reply": f"API connection error ({type(error).__name__})", "seconds": 0,
                       "tokens_in": 0, "tokens_out": 0}
            out.update(intent=intent, question=question, expected=expected, ok=out["query"] == expected)
            results[group].append(out)
            time.sleep(1)                                                # stay under the free tier's tokens per minute
    return results


def main():
    load_dotenv(M3 / ".env")
    models = sys.argv[1:] or ["openai/gpt-oss-20b"]
    for model in models:
        results = run(model)
        (M3 / ".export_run").mkdir(exist_ok=True)
        (M3 / ".export_run" / f"query_selector_{model.replace('/', '_')}.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        calls = [r for group in results.values() for r in group]
        print(f"\n=== {model}")
        for group, rows in results.items():
            print(f"   {group:<12} {sum(r['ok'] for r in rows)} of {len(rows)} right")
        print(f"   mean latency {sum(r['seconds'] for r in calls) / len(calls):.2f}s | mean tokens in "
              f"{sum(r['tokens_in'] for r in calls) / len(calls):.0f} / out {sum(r['tokens_out'] for r in calls) / len(calls):.0f}")
        for r in calls:
            if not r["ok"]:
                print(f"   MISS {r['intent']}: \"{r['question']}\" -> {r['query']} (expected {r['expected']}; "
                      f"reply {r['reply']!r:.60})")


if __name__ == "__main__":
    main()
