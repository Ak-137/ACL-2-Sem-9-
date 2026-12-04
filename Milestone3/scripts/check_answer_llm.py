"""Steps 3.1-3.3 check: the grounded prompt with the 3 answer models (D18) on our 36 data questions, zero-shot or
few-shot (--few-shot: the 3 worked examples of retrieval/few_shot.py, D20) on the same rows.

For every question: run the query, ask each model, and flag numbers in the answer that are not in the rows, the
question, the entity names or the scope line (a share may be written as a percentage). Flags are for a human to read:
they are not the final faithfulness metric (step 3.5, D22). Also forces one failure (an unknown model id) to show the
fallback: "API connection error" + the rows read directly.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_answer_llm.py [--few-shot] [model ...]
Writes .export_run/answers_<zero|few>_shot.json (every prompt and answer) and .md (to read).
"""
import json
import re
import statistics
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from dotenv import load_dotenv                                           # noqa: E402
from neo4j import GraphDatabase                                          # noqa: E402

from check_templates import EXAMPLE_ENTITIES, resolve                    # noqa: E402
from retrieval.answer_llm import ANSWER_MODELS, answer, make_answer_llm  # noqa: E402
from retrieval.answers import API_ERROR                                  # noqa: E402
from retrieval.entities import describe, load_lexicons                   # noqa: E402
from retrieval.few_shot import few_shot_examples                         # noqa: E402
from retrieval.intents import INTENTS, scope_line                        # noqa: E402
from retrieval.templates import run_template                             # noqa: E402

NUMBER = re.compile(r"\d+(?:\.\d+)?")


LIST_NUMBER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)          # "1. Leclerc" - the list's own numbering


def numbers(text):
    return {float(n) for n in NUMBER.findall(LIST_NUMBER.sub("", str(text)).replace(",", ""))}


def allowed_numbers(question, names, rows, scope):
    allowed = numbers(question) | numbers(" ".join(names.values())) | numbers(scope) | {float(len(rows)), 1.0}
    for row in rows:
        for value in row.values():
            for x in numbers(json.dumps(value, ensure_ascii=False)):
                allowed |= {x, round(x), round(x, 1), round(x, 2), round(x * 100), round(x * 100, 1), round(x * 100, 2)}
    return allowed


def entity_names(lex, ids):
    return {slot: (describe(lex, slot, value) if slot in ("driver", "driver2", "constructor", "circuit", "race")
                   else str(value)) for slot, value in ids.items()}


def main():
    load_dotenv(M3 / ".env")
    few = "--few-shot" in sys.argv
    mode = "few_shot" if few else "zero_shot"
    examples = few_shot_examples() if few else []
    models = [a for a in sys.argv[1:] if not a.startswith("--")] or list(ANSWER_MODELS)
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    cases = []
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as db:
        lex = load_lexicons(db)
        for intent, spec in INTENTS.items():
            for question, query_id in spec["examples"]:
                if question in EXAMPLE_ENTITIES:
                    ids = resolve(db, EXAMPLE_ENTITIES[question])
                    _, _, rows = run_template(db, intent, query_id, ids)
                    cases.append({"question": question, "intent": intent, "query": query_id,
                                  "names": entity_names(lex, ids), "rows": rows})
    driver.close()

    results, md = [], [f"# {mode.replace('_', '-')} answers (steps 3.1-3.3 check)\n"]
    for model in models:
        llm = make_answer_llm(model, retries=8)
        stats = {"answered": 0, "api_error": 0, "flagged": 0, "seconds": [], "in": [], "out": []}
        print(f"=== {model}")
        for case in cases:
            out = answer(llm, model, case["question"], case["intent"], case["query"], case["names"], case["rows"],
                         examples)
            extra = sorted(numbers(out["answer"]) - allowed_numbers(case["question"], case["names"], case["rows"],
                                                                    scope_line(case["intent"], case["query"])))
            stats["answered"] += out["ok"]
            stats["api_error"] += not out["ok"]
            stats["flagged"] += bool(extra) and out["ok"]
            if out["ok"] and out["prompt"]:
                stats["seconds"].append(out["seconds"])
                stats["in"].append(out["tokens_in"])
                stats["out"].append(out["tokens_out"])
            results.append({**case, **out, "mode": mode, "numbers_not_in_rows": extra})
            if extra or not out["ok"]:
                print(f"  [{'FLAG' if out['ok'] else 'ERROR'}] {case['question']} -> numbers not in the rows: {extra}"
                      f"{'' if out['ok'] else ' ' + str(out['error'])[:120]}")
        mean = lambda xs: statistics.mean(xs) if xs else 0  # noqa: E731
        print(f"  answered {stats['answered']}/{len(cases)} | API errors {stats['api_error']} | answers with numbers "
              f"not in the rows {stats['flagged']} | mean latency {mean(stats['seconds']):.2f}s | mean tokens in "
              f"{mean(stats['in']):.0f} / out {mean(stats['out']):.0f}")
    for case in cases:
        md.append(f"## {case['question']}\n`{case['intent']}.{case['query']}` - {len(case['rows'])} row(s)\n")
        for r in results:
            if r["question"] == case["question"]:
                flag = f" **numbers not in the rows: {r['numbers_not_in_rows']}**" if r["numbers_not_in_rows"] else ""
                md.append(f"**{r['model']}** ({r['seconds']:.1f}s){flag}\n\n{r['answer']}\n")

    print("=== forced failure (unknown model id)")
    case = cases[0]
    out = answer(make_answer_llm("no-such-model", retries=0), "no-such-model", case["question"], case["intent"],
                 case["query"], case["names"], case["rows"])
    print(f"  {'OK' if out['answer'].startswith(API_ERROR) and not out['ok'] else 'FAIL'}: {out['answer'][:160]!r}")

    (M3 / ".export_run" / f"answers_{mode}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                                              encoding="utf-8")
    (M3 / ".export_run" / f"answers_{mode}.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
