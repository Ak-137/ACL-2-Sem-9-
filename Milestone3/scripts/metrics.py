"""Step 3.5 (decision D22): the answer metrics for every model, from the answer files written by check_answer_llm.py.

  correctness    the answer contains the key values of the gold rows (KEY below: the columns that answer the
                 question; names by surname or first word, numbers with rounding/percent allowed, dates as ISO or
                 day + month name + year); an empty result must give the fixed "no data" message
  faithfulness   (automatic) no number and no known driver or team name in the answer that is not in the context
                 (question, entity names, rows, scope line)
  manual read    every list answer and every answer that fails either check is printed for a human to read (an
                 automatic check cannot see a wrong pairing, e.g. a driver given another driver's team)
  out-of-scope   share of out-of-scope questions answered with the fixed refusal (routing only, no model call)
  latency, tokens  means per model
Explanation fidelity (the podium explanations) is added in Phase 4.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\metrics.py answers_zero_shot.json [answers_few_shot.json]
Writes .export_run/metrics.md (table + the answers to read by hand).
"""
import json
import re
import statistics
import sys
from pathlib import Path

M3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(M3))
sys.path.insert(0, str(M3 / "scripts"))

from neo4j import GraphDatabase                                          # noqa: E402

from check_answer_llm import allowed_numbers, numbers                    # noqa: E402
from retrieval.answers import NO_DATA, OUT_OF_SCOPE                      # noqa: E402
from retrieval.dialogue import Session, turn                             # noqa: E402
from retrieval.entities import COMMON_WORDS, ORDINARY_WORD_SURNAMES, load_lexicons, normalize  # noqa: E402
from retrieval.intents import INTENTS, scope_line                        # noqa: E402

ALL = "all"         # every row; otherwise only the first row
KEY = {
    ("driver_performance", "podiums"): (["podiums"], None), ("driver_performance", "wins"): (["wins"], None),
    ("driver_performance", "avg_finish"): (["avg_finish"], None), ("driver_performance", "points"): (["points"], None),
    ("driver_performance", "starts"): (["starts"], None), ("driver_performance", "results_list"): (["season", "points"], ALL),
    ("constructor_performance", "reliability"): (["finish_rate", "mechanical_failure_rate"], None),
    ("constructor_performance", "points"): (["points"], None), ("constructor_performance", "wins"): (["wins"], None),
    ("constructor_performance", "podiums"): (["podium_finishes"], None),
    ("head_to_head", "ahead"): (["driver_1_ahead", "driver_2_ahead"], None),
    ("head_to_head", "points"): (["driver_1_points", "driver_2_points"], None),
    ("head_to_head", "qualifying"): (["driver_1_ahead", "driver_2_ahead"], None),
    ("head_to_head", "races_list"): (["race"], ALL),
    ("race_facts", "winner"): (["driver"], None), ("race_facts", "podium"): (["driver"], ALL),
    ("race_facts", "races_at_circuit"): (["season", "winner"], ALL),
    ("race_facts", "circuit_location"): (["location", "country"], None),
    ("qualifying_grid", "most_gained"): (["driver", "places_gained"], None),
    ("qualifying_grid", "pole_sitter"): (["driver"], None), ("qualifying_grid", "poles_count"): (["poles"], None),
    ("qualifying_grid", "qualifying_order"): (["driver"], ALL),
    ("pit_stops", "fastest_stop"): (["driver", "pit_lane_time_s"], None),
    ("pit_stops", "avg_stops"): (["avg_stops_per_driver"], None),
    ("pit_stops", "stops_list"): (["lap", "pit_lane_time_s"], ALL), ("pit_stops", "stop_count"): (["pit_stops"], None),
    ("season_history", "team_changes"): (["driver", "team_in_first_season", "team_in_second_season"], ALL),
    ("season_history", "points_leader"): (["driver", "points"], None),
    ("season_history", "drivers_list"): (["driver"], ALL), ("season_history", "race_count"): (["races"], None),
    ("fastest_laps", "race_fastest"): (["driver", "lap_time"], None), ("fastest_laps", "count"): (["fastest_laps"], None),
    ("fastest_laps", "top_team"): (["team", "fastest_laps"], None),
    ("fastest_laps", "circuit_record"): (["driver", "lap_time"], None),
    ("driver_profile", "debut"): (["season", "race"], None), ("driver_profile", "age_first_win"): (["age_years"], None),
    ("driver_profile", "born"): (["born"], None), ("driver_profile", "seasons"): (["seasons"], None),
}
DASHES = re.compile("[\u2010-\u2015\u2212]")                       # "1999‑11‑13" written with non-ASCII dashes


def plain_text(text):
    return normalize(DASHES.sub("-", text))


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]


def number_present(x, said):
    variants = {x, round(x), round(x, 1), round(x, 2), round(x * 100), round(x * 100, 1), round(x * 100, 2)}
    return bool(variants & said)


def value_present(value, text, said, column=""):
    """Is one gold value in the answer? text = normalized answer, said = the numbers in it."""
    if isinstance(value, list):
        return all(value_present(v, text, said, column) for v in value)
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return number_present(float(value), said)
    value = str(value)
    if re.fullmatch(r"\d{4}-\d\d-\d\d", value):                       # a date: ISO, or day + month name + year
        year, month, day = value.split("-")
        return value in text or (float(year) in said and float(day) in said and MONTHS[int(month) - 1] in text)
    if re.fullmatch(r"\d+(\.\d+)?", value):                             # a number stored as text ("27.489", "9")
        return value in text or number_present(float(value), said)
    if re.fullmatch(r"[\d:.]+", value):                                  # a time ("1:26.103")
        return value in text
    target = normalize(value)
    words = target.split()
    if target in text:
        return True
    if "team" in column or "constructor" in column:                      # "Alpine F1 Team" -> "alpine"
        return len(words[0]) >= 3 and words[0] in text
    return words[-1] in text                                             # a driver by surname


def correct(case):
    if not case["rows"]:
        return case["answer"].strip() == NO_DATA
    columns, which = KEY.get((case["intent"], case["query"]), ([k for k in case["rows"][0] if not k.startswith("total_")], ALL))
    rows = case["rows"] if which == ALL else case["rows"][:1]
    text = plain_text(case["answer"])
    said = numbers(DASHES.sub("-", case["answer"]))
    return all(value_present(row.get(col), text, said, col) for row in rows for col in columns if col in row)


def known_names(lex):
    names = set()
    for name in list(lex["driver"]) + list(lex["constructor"]):
        if len(name) >= 4 and name not in COMMON_WORDS and name not in lex["common"] \
                and name not in ORDINARY_WORD_SURNAMES and name not in MONTHS:
            names.add(name)
    return names


def unfaithful(case, names):
    context = case["question"] + " " + json.dumps(case["rows"], ensure_ascii=False) + " " + \
        " ".join(case["names"].values()) + " " + (scope_line(case["intent"], case["query"]) or "")
    extra_numbers = sorted(numbers(case["answer"]) - allowed_numbers(case["question"], case["names"], case["rows"],
                                                                      scope_line(case["intent"], case["query"])))
    text, ctx = plain_text(case["answer"]), plain_text(context)
    extra_names = sorted(n for n in names if re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", text)
                         and not re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])", ctx))
    return extra_numbers, extra_names


def main():
    files = [M3 / ".export_run" / f for f in (sys.argv[1:] or ["answers_zero_shot.json"])]
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as db:
        lex = load_lexicons(db)
    driver.close()
    names = known_names(lex)

    oos = [q for q, _ in INTENTS["out_of_scope"]["examples"]]
    refused = sum(turn(q, Session(), lex, "rules", None)["kind"] == "out_of_scope" for q in oos)

    table = ["| Mode | Model | Correct | Faithful (automatic) | Mean latency | Mean tokens in / out |",
             "|---|---|---|---|---|---|"]
    to_read = ["\n## Answers to read by hand (lists and every failed check)\n"]
    for file in files:
        cases = json.loads(file.read_text(encoding="utf-8"))
        for model in dict.fromkeys(c["model"] for c in cases):
            mine = [c for c in cases if c["model"] == model and c["ok"]]
            right = faithful = 0
            for c in mine:
                ok_c = correct(c)
                extra_numbers, extra_names = unfaithful(c, names)
                ok_f = not extra_numbers and not extra_names
                right += ok_c
                faithful += ok_f
                if not ok_c or not ok_f or len(c["rows"]) > 1:
                    why = ([] if ok_c else ["key value missing"]) + \
                          ([f"numbers not in context {extra_numbers}"] if extra_numbers else []) + \
                          ([f"names not in context {extra_names}"] if extra_names else [])
                    to_read.append(f"**{c.get('mode', file.stem)} · {model} · {c['question']}** "
                                   f"({len(c['rows'])} rows){' - ' + '; '.join(why) if why else ' - list'}\n\n{c['answer']}\n")
            timed = [c for c in mine if c["prompt"]]
            mean = lambda key: statistics.mean(c[key] for c in timed) if timed else 0  # noqa: E731
            table.append(f"| {mine[0].get('mode', file.stem) if mine else file.stem} | {model} | {right}/{len(mine)} | "
                         f"{faithful}/{len(mine)} | {mean('seconds'):.2f} s | {mean('tokens_in'):.0f} / {mean('tokens_out'):.0f} |")
    report = ["# Answer metrics (step 3.5)\n", "\n".join(table),
              f"\nOut-of-scope refusal (routing, no model call): {refused}/{len(oos)} answered with \"{OUT_OF_SCOPE}\"\n"]
    print("\n".join(report))
    (M3 / ".export_run" / "metrics.md").write_text("\n".join(report + to_read), encoding="utf-8")


if __name__ == "__main__":
    main()
