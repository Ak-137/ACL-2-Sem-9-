"""Step 1.2 check: every example question of retrieval/intents.py returns the right rows from the graph.

For each example it:
  1. resolves the entities by hand (the entity extractor comes in Phase 2), e.g. "leclerc" -> driverId 844;
  2. runs the query the example names (the LLM query selector is checked separately, scripts/check_query_selector.py)
     and its subgraph query, if any;
  3. computes the same answer a second, independent way: with pandas on the raw Kaggle CSVs in ../data/raw.
The example passes when the graph returns rows and the graph answer equals the CSV answer.

Run from the Milestone3 folder:   .venv\\Scripts\\python scripts\\check_templates.py   [--cypher]
"""
import re
import sys
from pathlib import Path

import pandas as pd

M3 = Path(__file__).resolve().parents[1]
REPO = M3.parent
sys.path.insert(0, str(M3))

from neo4j import GraphDatabase                                          # noqa: E402

from retrieval.intents import INTENTS                                    # noqa: E402
from retrieval.templates import (MAX_STOP_MS, MECHANICAL, NON_START, SLOTS, TEMPLATES,       # noqa: E402
                                 missing_slots, run_subgraph, run_template)

# Entities of each example, written by hand as the extractor would find them (refs and years, resolved to IDs below)
EXAMPLE_ENTITIES = {
    "How many podiums did Leclerc get in 2022?": {"driver": "leclerc", "season": 2022},
    "How many wins did Lewis Hamilton have at Silverstone before 2020?": {"driver": "hamilton", "circuit": "silverstone", "year_to": 2019},
    "What was Alonso's average finishing position at Monaco?": {"driver": "alonso", "circuit": "monaco"},
    "List Max Verstappen's results at Interlagos.": {"driver": "max_verstappen", "circuit": "interlagos"},
    "How reliable was Williams between 2014 and 2021?": {"constructor": "williams", "year_from": 2014, "year_to": 2021},
    "How many points did Ferrari score in 2019?": {"constructor": "ferrari", "season": 2019},
    "How many wins did McLaren get at Monza?": {"constructor": "mclaren", "circuit": "monza"},
    "How many podiums did Red Bull get between 2010 and 2013?": {"constructor": "red_bull", "year_from": 2010, "year_to": 2013},
    "Who finished ahead more often, Norris or Ricciardo at McLaren?": {"driver": "norris", "driver2": "ricciardo", "constructor": "mclaren"},
    "Did Hamilton or Rosberg score more points as teammates in 2016?": {"driver": "hamilton", "driver2": "rosberg", "season": 2016},
    "Who out-qualified the other more often in 2019, Vettel or Leclerc?": {"driver": "vettel", "driver2": "leclerc", "season": 2019},
    "In which races did Bottas finish ahead of Hamilton in 2019?": {"driver": "bottas", "driver2": "hamilton", "season": 2019},
    "Who won the 2019 German Grand Prix?": {"race": (2019, "German Grand Prix")},
    "Who was on the podium at the 2021 Abu Dhabi Grand Prix?": {"race": (2021, "Abu Dhabi Grand Prix")},
    "Which races were held at Imola between 2020 and 2024?": {"circuit": "imola", "year_from": 2020, "year_to": 2024},
    "Where is the Suzuka circuit?": {"circuit": "suzuka"},
    "Which driver gained the most places from the grid at Monza in 2021?": {"race": (2021, "Italian Grand Prix")},
    "Who took pole position at the 2023 Singapore Grand Prix?": {"race": (2023, "Singapore Grand Prix")},
    "How many pole positions did Verstappen take in 2023?": {"driver": "max_verstappen", "season": 2023},
    "What was the qualifying order at the 2021 Monaco Grand Prix?": {"race": (2021, "Monaco Grand Prix")},
    "What was the fastest pit stop at the 2023 Qatar Grand Prix?": {"race": (2023, "Qatar Grand Prix")},
    "On average, how many pit stops did drivers make at the 2022 Monaco Grand Prix?": {"race": (2022, "Monaco Grand Prix")},
    "Show Hamilton's pit stops at the 2021 British Grand Prix.": {"driver": "hamilton", "race": (2021, "British Grand Prix")},
    "How many pit stops did Pérez make in 2022?": {"driver": "perez", "season": 2022},
    "Which drivers changed teams between 2022 and 2023?": {"year_from": 2022, "year_to": 2023},
    "Who scored the most points in 2008?": {"season": 2008},
    "List the drivers who raced in 2024.": {"season": 2024},
    "How many races were there in the 2021 season?": {"season": 2021},
    "Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?": {"race": (2021, "Abu Dhabi Grand Prix")},
    "How many fastest laps did Hamilton set in 2020?": {"driver": "hamilton", "season": 2020},
    "Which team set the most fastest laps in 2023?": {"season": 2023},
    "What is the fastest race lap ever recorded at Monza?": {"circuit": "monza"},
    "When and where did Max Verstappen make his F1 debut?": {"driver": "max_verstappen"},
    "How old was Vettel when he won his first race?": {"driver": "vettel"},
    "When was Lando Norris born?": {"driver": "norris"},
    "How many seasons did Räikkönen race in Formula 1?": {"driver": "raikkonen"},
}


def resolve(session, entities):
    """Refs -> IDs, as the Phase 2 extractor will do (names never reach the templates, decision D34)."""
    lookups = {
        "driver": "MATCH (n:Driver {driverRef: $v}) RETURN n.driverId AS id",
        "driver2": "MATCH (n:Driver {driverRef: $v}) RETURN n.driverId AS id",
        "constructor": "MATCH (n:Constructor {constructorRef: $v}) RETURN n.constructorId AS id",
        "circuit": "MATCH (n:Circuit {circuitRef: $v}) RETURN n.circuitId AS id",
    }
    ids = {}
    for slot, value in entities.items():
        if slot in lookups:
            ids[slot] = session.run(lookups[slot], v=value).single()["id"]
        elif slot == "race":
            ids[slot] = session.run("MATCH (r:Race {year: $y, name: $n}) RETURN r.raceId AS id",
                                    y=value[0], n=value[1]).single()["id"]
        else:
            ids[slot] = value
    return ids


# ------------------------------------------------------------------------------------------------------------------
# The same answers computed independently with pandas from the raw Kaggle CSVs
# ------------------------------------------------------------------------------------------------------------------
def load_csvs():
    def read(name):
        return pd.read_csv(REPO / "data" / "raw" / f"{name}.csv", na_values="\\N")
    races = read("races")[["raceId", "year", "circuitId", "name", "date"]]
    drivers = read("drivers")
    drivers["full"] = drivers.forename + " " + drivers.surname
    teams = read("constructors").rename(columns={"name": "team"})
    results = read("results").merge(races, on="raceId").merge(read("status"), on="statusId")
    results = results.merge(drivers[["driverId", "full"]], on="driverId").merge(teams[["constructorId", "team"]], on="constructorId")
    return {
        "races": races, "drivers": drivers, "circuits": read("circuits"), "results": results,
        "starts": results[~results.status.isin(NON_START)],
        "quali": read("qualifying").merge(races, on="raceId").merge(drivers[["driverId", "full"]], on="driverId"),
        "pits": read("pit_stops").merge(races, on="raceId").merge(drivers[["driverId", "full"]], on="driverId"),
    }


def years(df, e):
    low, high = e.get("year_from", e.get("season")), e.get("year_to", e.get("season"))
    if low is not None:
        df = df[df.year >= low]
    if high is not None:
        df = df[df.year <= high]
    return df


def lap_seconds(text):
    minutes, _, seconds = text.rpartition(":")
    return (int(minutes) * 60 if minutes else 0) + float(seconds)


def pair(csv_name, c, e, team=None):
    """Rows of driver and driver2 in the same race (optionally both for one team), merged side by side."""
    df = years(c[csv_name], e)
    a, b = df[df.driverId == e["driver"]], df[df.driverId == e["driver2"]]
    if team is not None:
        a, b = a[a.constructorId == team], b[b.constructorId == team]
    return a.merge(b, on="raceId", suffixes=("_a", "_b"))


def team_changes(c, e):
    df = c["results"][c["results"].year.isin([e["year_from"], e["year_to"]])]
    entries = df.groupby(["driverId", "year", "constructorId"]).size().reset_index(name="n")
    entries = entries.sort_values(["n", "constructorId"], ascending=[False, True]).drop_duplicates(["driverId", "year"])
    wide = entries.pivot(index="driverId", columns="year", values="constructorId").dropna()
    return int((wide[e["year_from"]] != wide[e["year_to"]]).sum())


def csv_answer(question, c, e):
    """Returns {column: expected value}; '_rows' = number of rows the template should return."""
    s, q, res = c["starts"], c["quali"], c["results"]
    p = c["pits"][c["pits"].milliseconds < MAX_STOP_MS]      # D36: stops of 5 minutes or more are not counted
    drv = s[s.driverId == e.get("driver")]
    team = s[s.constructorId == e.get("constructor")]
    race = res[res.raceId == e.get("race")]
    if question.startswith("How many podiums did Leclerc"):
        d = years(drv, e)
        return {"podiums": d[d.position <= 3].raceId.nunique(), "starts": d.raceId.nunique()}
    if question.startswith("How many wins did Lewis Hamilton"):
        d = years(drv[drv.circuitId == e["circuit"]], e)
        return {"wins": d[d.position == 1].raceId.nunique(), "starts": d.raceId.nunique()}
    if question.startswith("What was Alonso's average"):
        d = drv[drv.circuitId == e["circuit"]]
        return {"avg_finish": round(d.positionOrder.mean(), 2), "starts": d.raceId.nunique()}
    if question.startswith("List Max Verstappen's results"):
        return {"total_results": len(drv[drv.circuitId == e["circuit"]])}
    if question.startswith("How reliable was Williams"):
        d = years(team, e)
        finished = d.status.eq("Finished") | d.status.str.startswith("+")
        mechanical = d.status.isin(MECHANICAL)                 # D40: both numbers
        return {"car_starts": len(d), "classified_finishes": int(finished.sum()),
                "finish_rate": round(finished.sum() / len(d), 4), "mechanical_failures": int(mechanical.sum()),
                "mechanical_failure_rate": round(mechanical.sum() / len(d), 4)}
    if question.startswith("How many points did Ferrari"):
        return {"points": years(team, e).points.sum()}
    if question.startswith("How many wins did McLaren"):
        return {"wins": int((team[team.circuitId == e["circuit"]].position == 1).sum())}
    if question.startswith("How many podiums did Red Bull"):
        return {"podium_finishes": int((years(team, e).position <= 3).sum())}
    if question.startswith("Who finished ahead more often"):
        m = pair("starts", c, e, team=e["constructor"])
        return {"shared_races": m.raceId.nunique(), "driver_1_ahead": int((m.positionOrder_a < m.positionOrder_b).sum()),
                "driver_2_ahead": int((m.positionOrder_b < m.positionOrder_a).sum())}
    if question.startswith("Did Hamilton or Rosberg"):
        m = pair("starts", c, e)
        return {"driver_1_points": m.points_a.sum(), "driver_2_points": m.points_b.sum()}
    if question.startswith("Who out-qualified"):
        m = pair("quali", c, e)
        return {"driver_1_ahead": int((m.position_a < m.position_b).sum()),
                "driver_2_ahead": int((m.position_b < m.position_a).sum())}
    if question.startswith("In which races did Bottas"):
        m = pair("starts", c, e)
        return {"total_races": int((m.positionOrder_a < m.positionOrder_b).sum())}
    if question.startswith("Who won the 2019"):
        return {"driver": race[race.position == 1].full.iloc[0]}
    if question.startswith("Who was on the podium"):
        return {"driver": list(race[race.position <= 3].sort_values(["position", "full"]).full)}
    if question.startswith("Which races were held at Imola"):
        return {"total_races": len(years(c["races"][c["races"].circuitId == e["circuit"]], e))}
    if question.startswith("Where is the Suzuka"):
        return {"country": c["circuits"].set_index("circuitId").loc[e["circuit"], "country"]}
    if question.startswith("Which driver gained the most"):
        d = race[race.position.notna()]                   # grid - position as stored ("for now", decision D38)
        return {"places_gained": int((d.grid - d.position).max())}
    if question.startswith("Who took pole"):
        return {"driver": q[(q.raceId == e["race"]) & (q.position == 1)].full.iloc[0]}
    if question.startswith("How many pole positions"):
        return {"poles": int((years(q[q.driverId == e["driver"]], e).position == 1).sum())}
    if question.startswith("What was the qualifying order"):
        return {"driver": list(q[q.raceId == e["race"]].sort_values("position").head(10).full)}
    if question.startswith("What was the fastest pit stop"):
        d = p[p.raceId == e["race"]]
        return {"driver": d.loc[d.milliseconds.idxmin(), "full"]}
    if question.startswith("On average, how many pit stops"):
        stops = p[p.raceId == e["race"]].groupby("driverId").size()
        return {"avg_stops_per_driver": round(stops.mean(), 2), "total_stops": int(stops.sum())}
    if question.startswith("Show Hamilton's pit stops"):
        return {"_rows": len(p[(p.raceId == e["race"]) & (p.driverId == e["driver"])])}
    if question.startswith("How many pit stops did"):
        return {"pit_stops": len(years(p[p.driverId == e["driver"]], e))}
    if question.startswith("Which drivers changed teams"):
        return {"total_drivers": team_changes(c, e)}
    if question.startswith("Who scored the most points"):
        totals = years(res, e).groupby("full").points.sum().sort_values(ascending=False)
        return {"driver": totals.index[0], "points": totals.iloc[0]}
    if question.startswith("List the drivers who raced"):
        return {"total_drivers": years(s, e).driverId.nunique()}
    if question.startswith("How many races were there"):
        return {"races": len(years(c["races"], e))}
    if question.startswith("Who set the fastest lap"):
        d = race[race["rank"] == 1]
        return {"driver": d.full.iloc[0], "lap_time": d.fastestLapTime.iloc[0]}
    if question.startswith("How many fastest laps"):
        return {"fastest_laps": int((years(drv, e)["rank"] == 1).sum())}
    if question.startswith("Which team set the most"):
        counts = years(res[res["rank"] == 1], e).groupby("team").size().sort_values(ascending=False)
        return {"team": counts.index[0], "fastest_laps": int(counts.iloc[0])}
    if question.startswith("What is the fastest race lap"):
        d = res[(res.circuitId == e["circuit"]) & res.fastestLapTime.notna()].copy()
        d["secs"] = d.fastestLapTime.map(lap_seconds)
        best = d.loc[d.secs.idxmin()]
        return {"driver": best.full, "lap_time": best.fastestLapTime}
    if question.startswith("When and where did Max Verstappen"):
        first = drv.sort_values("date").iloc[0]
        return {"race": first["name"], "season": int(first.year)}
    if question.startswith("How old was Vettel"):
        first = drv[drv.position == 1].sort_values("date").iloc[0]
        dob = pd.Timestamp(c["drivers"].set_index("driverId").loc[e["driver"], "dob"])
        day = pd.Timestamp(first.date)
        return {"age_years": day.year - dob.year - ((day.month, day.day) < (dob.month, dob.day))}
    if question.startswith("When was Lando Norris born"):
        return {"born": c["drivers"].set_index("driverId").loc[e["driver"], "dob"]}
    if question.startswith("How many seasons did"):
        return {"seasons": int(drv.year.nunique())}
    return {}


# Extra cases for the "for now" choice (D36-D43: graph output as is), checked like the examples against the CSVs
REGRESSION_CASES = [
    # D39: the graph has 4 rows for positions 1-3 (Moss and Brooks shared car #20); all 4 must be shown
    ("race_facts", "podium", "Who was on the podium at the 1957 British Grand Prix?", {"race": (1957, "British Grand Prix")}),
    # D38: grid 0 (Albon's pit-lane start) is used as stored, not recoded
    ("qualifying_grid", "most_gained", "Which driver gained the most places from the grid at the 2019 Russian Grand Prix?",
     {"race": (2019, "Russian Grand Prix")}),
]

# One set of entities per intent that fills every slot its queries need: used to run EVERY template once
SMOKE_ENTITIES = {
    "driver_performance": {"driver": "hamilton", "season": 2020},
    "constructor_performance": {"constructor": "ferrari", "season": 2019},
    "head_to_head": {"driver": "hamilton", "driver2": "rosberg", "season": 2016},
    "race_facts": {"race": (2019, "German Grand Prix"), "circuit": "monza"},
    "qualifying_grid": {"race": (2021, "Italian Grand Prix"), "driver": "max_verstappen", "season": 2023},
    "pit_stops": {"race": (2023, "Qatar Grand Prix"), "driver": "max_verstappen", "season": 2023},  # Hamilton retired on lap 1 there
    "season_history": {"season": 2021, "year_from": 2020, "year_to": 2021},
    "fastest_laps": {"race": (2021, "Abu Dhabi Grand Prix"), "driver": "hamilton", "circuit": "monza", "season": 2020},
    "driver_profile": {"driver": "alonso"},
}
ALLOWED_PARAMS = set(SLOTS) | {"non_start", "max_stop_ms", "mechanical"}


def rule_problems(name, cypher):
    """The brief's template rules that can be checked from the text."""
    problems = []
    unknown = set(re.findall(r"\$(\w+)", cypher)) - ALLOWED_PARAMS
    if unknown:
        problems.append(f"{name}: unknown parameters {unknown}")
    after_last_match = cypher[cypher.rfind("MATCH"):]
    aggregated = re.search(r"\b(count|sum|avg|min|max)\(", after_last_match) and "UNWIND" not in after_last_match
    if not cypher.rstrip().splitlines()[-1].strip().startswith("LIMIT") and not aggregated:
        problems.append(f"{name}: does not end with LIMIT or an aggregation")
    return problems


def check_all_templates(session):
    """Run every template once (not only the examples) and check the rules of the brief."""
    problems, ran = [], 0
    for (intent, query_id), spec in TEMPLATES.items():
        name = f"{intent}.{query_id}"
        problems += rule_problems(name, spec["cypher"])
        if spec["subgraph"] and not spec["subgraph"].rstrip().splitlines()[-1].strip().startswith("LIMIT"):
            problems.append(f"{name}: subgraph query does not end with LIMIT")
        try:
            entities = resolve(session, SMOKE_ENTITIES[intent])
            _, _, rows = run_template(session, intent, query_id, entities)
            graph = run_subgraph(session, intent, query_id, entities)
            ran += 1
            if not rows:
                problems.append(f"{name}: no rows for {SMOKE_ENTITIES[intent]}")
            if graph is not None and not graph["edges"]:
                problems.append(f"{name}: empty subgraph")
        except Exception as error:                                          # noqa: BLE001 - report any Cypher error
            problems.append(f"{name}: {type(error).__name__}: {error}")
    missing = [f"{i}.{m}" for i, s in INTENTS.items() if i not in ("out_of_scope", "predict_podium")
               for m in s["queries"] if (i, m) not in TEMPLATES]
    problems += [f"{name}: no template" for name in missing]
    return ran, problems


def same(graph_value, csv_value):
    if isinstance(csv_value, float) or isinstance(graph_value, float):
        return graph_value is not None and abs(float(graph_value) - float(csv_value)) < 1e-6
    return graph_value == csv_value


def main():
    show_cypher = "--cypher" in sys.argv
    config = {}
    for line in (M3 / "config.txt").read_text(encoding="utf-8-sig").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()
    csv = load_csvs()
    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    passed, subgraphs, total = 0, 0, 0
    with driver.session(**({"database": config["DATABASE"]} if config.get("DATABASE") else {})) as session:
        examples = [(intent, query_id, question, EXAMPLE_ENTITIES[question]) for intent, spec in INTENTS.items()
                    if spec["queries"] and intent != "predict_podium" for question, query_id in spec["examples"]]
        for group in (examples, REGRESSION_CASES):
            for intent, query_id, question, refs in group:
                total += 1
                entities = resolve(session, refs)
                missing = missing_slots(intent, query_id, entities)
                cypher, params, rows = run_template(session, intent, query_id, entities)
                expected = csv_answer(question, csv, entities)
                checks = []
                for column, value in expected.items():
                    if column == "_rows":
                        got = len(rows)
                    elif isinstance(value, list):
                        got = [row.get(column) for row in rows]
                    else:
                        got = rows[0].get(column) if rows else None
                    checks.append((column, got, value, same(got, value)))
                graph = run_subgraph(session, intent, query_id, entities)
                ok = bool(rows) and not missing and bool(expected) and all(c[3] for c in checks) \
                    and (graph is None or bool(graph["edges"]))
                passed += ok
                print(f"\n[{'OK ' if ok else 'FAIL'}] {intent}.{query_id}   \"{question}\"")
                print(f"       params: { {k: v for k, v in params.items() if v is not None and k not in ('non_start', 'max_stop_ms', 'mechanical')} }"
                      + (f"   MISSING {missing}" if missing else ""))
                for row in rows[:3]:
                    print(f"       {row}")
                if len(rows) > 3:
                    print(f"       ... {len(rows)} rows")
                print("       CSV check: " + ("; ".join(f"{col} graph {got} / csv {val}" + ("" if good else "  <-- DIFFERENT")
                                                       for col, got, val, good in checks) or "none"))
                if graph is not None:
                    subgraphs += bool(graph["edges"])
                    print(f"       subgraph: {len(graph['nodes'])} nodes, {len(graph['edges'])} relationships | "
                          f"{', '.join(graph['patterns'])}")
                if show_cypher:
                    print("       " + cypher.replace("\n", "\n       "))
        ran, problems = check_all_templates(session)
    driver.close()
    print(f"\n{passed} of {total} checks (36 examples + {len(REGRESSION_CASES)} rule cases) return rows that match "
          f"the CSVs | {subgraphs} subgraphs drawn")
    print(f"{ran} of {len(TEMPLATES)} templates ran | rule problems: {len(problems)}")
    for problem in problems:
        print(f"   {problem}")


if __name__ == "__main__":
    main()
