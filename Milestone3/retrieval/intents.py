"""The intents of the assistant (decision D7) and the metrics inside each one (decision D8).

An intent is a family of questions, for example "how a driver did". Inside an intent, a metric picks the exact
question (wins, podiums, points ...) and therefore the Cypher template that answers it (Phase 1, step 1.2).

For every metric this file says:
  keywords  regular expressions that select the metric; they are checked in the order written and the first
            match wins, so the more specific metrics come first. No match -> the intent's default metric.
  required  entity slots the template must get; if one is missing, the assistant asks the user
  optional  entity slots the template may get; if missing, the template uses its default (e.g. the whole career)
  shows     "value" for a calculated answer, "subgraph" for looked-up records (decision D10),
            "prediction" for the podium-prediction view

Entity slots: driver, driver2, constructor, circuit, race, season, year_from, year_to, nationality.
Queries receive IDs and years, never names (decision D34). The counting rules (decision D9) live in the templates;
each intent's scope line tells the user what the data covers.

The keyword step is the same whichever intent classifier is deployed (rule-based or neural): the classifier picks
the intent, the keywords pick the metric inside it.

Check the examples:   .venv\\Scripts\\python retrieval\\intents.py
"""
import re

YEARS = ["season", "year_from", "year_to"]   # one season, or a range ("2014-2021", "before 2020", "since 2015")


def metric(keywords, required=(), optional=(), shows="value"):
    return {"keywords": list(keywords), "required": list(required), "optional": list(optional), "shows": shows}


INTENTS = {
    "driver_performance": {
        "description": "How a driver did: wins, podiums, points, starts or average finish, "
                       "in a season, a range of years or at a circuit.",
        "scope": "Grand Prix results only (sprint races are not in the graph); points as awarded at the time.",
        "brief": {"row": "Driver performance", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "results_list": metric([r"\blist\b", r"\bshow\b", r"\bresults at\b", r"\bevery race\b"],
                                   ["driver"], ["circuit"] + YEARS, "subgraph"),
            "avg_finish": metric([r"\baverage\b", r"\busually finish", r"\btypically finish"],
                                 ["driver"], ["circuit"] + YEARS),
            "podiums": metric([r"\bpodiums?\b", r"\btop (3|three)\b"], ["driver"], ["circuit"] + YEARS),
            "wins": metric([r"\bwins?\b", r"\bwon\b", r"\bvictor(y|ies)\b"], ["driver"], ["circuit"] + YEARS),
            "points": metric([r"\bpoints?\b", r"\bscored?\b"], ["driver"], ["circuit"] + YEARS),
            "starts": metric([r"\bstarts?\b", r"\bhow many races\b", r"\braces did\b"], ["driver"], ["circuit"] + YEARS),
            "summary": metric([], ["driver"], ["circuit"] + YEARS),
        },
        "default_metric": "summary",
        "examples": [
            ("How many podiums did Leclerc get in 2022?", "podiums"),
            ("How many wins did Hamilton have at Silverstone before 2020?", "wins"),
            ("What was Alonso's average finishing position at Monaco?", "avg_finish"),
            ("List Verstappen's results at Interlagos.", "results_list"),
        ],
    },
    "constructor_performance": {
        "description": "How a team did: points, wins, podiums or reliability, in a season, a range of years or at a circuit.",
        "scope": "Grand Prix results only; each car counts (two cars on the podium = two podiums); "
                 "reliability = share of entries classified as finished.",
        "brief": {"row": "Constructor performance", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "reliability": metric([r"\breliab", r"\bfinish rate\b", r"\bretire", r"\bdnfs?\b", r"\bmechanical\b"],
                                  ["constructor"], ["circuit"] + YEARS),
            "podiums": metric([r"\bpodiums?\b", r"\btop (3|three)\b"], ["constructor"], ["circuit"] + YEARS),
            "wins": metric([r"\bwins?\b", r"\bwon\b", r"\bvictor(y|ies)\b"], ["constructor"], ["circuit"] + YEARS),
            "points": metric([r"\bpoints?\b", r"\bscored?\b"], ["constructor"], ["circuit"] + YEARS),
            "summary": metric([], ["constructor"], ["circuit"] + YEARS),
        },
        "default_metric": "summary",
        "examples": [
            ("How reliable was Williams between 2014 and 2021?", "reliability"),
            ("How many points did Ferrari score in 2019?", "points"),
            ("How many wins did McLaren get at Monza?", "wins"),
            ("How many podiums did Red Bull get between 2010 and 2013?", "podiums"),
        ],
    },
    "head_to_head": {
        "description": "Two drivers compared in the races they both drove, usually as teammates: "
                       "who finished ahead, who scored more, who out-qualified whom.",
        "scope": "Only races both drivers took part in; qualifying comparisons from 1994.",
        "brief": {"row": "Head-to-head", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "races_list": metric([r"\bwhich races\b", r"\bin which race", r"\blist\b", r"\bshow\b"],
                                 ["driver", "driver2"], ["constructor"] + YEARS, "subgraph"),
            "qualifying": metric([r"qualif"], ["driver", "driver2"], ["constructor"] + YEARS),
            "points": metric([r"\bpoints?\b", r"\bscored?\b"], ["driver", "driver2"], ["constructor"] + YEARS),
            "ahead": metric([r"\bahead\b", r"\bbeat\b", r"\bin front\b", r"\bbetter\b"],
                            ["driver", "driver2"], ["constructor"] + YEARS),
        },
        "default_metric": "ahead",
        "examples": [
            ("Who finished ahead more often, Norris or Ricciardo at McLaren?", "ahead"),
            ("Did Hamilton or Rosberg score more points as teammates in 2016?", "points"),
            ("Who out-qualified the other more often in 2019, Vettel or Leclerc?", "qualifying"),
            ("In which races did Bottas finish ahead of Hamilton in 2019?", "races_list"),
        ],
    },
    "race_facts": {
        "description": "Facts about one race or one circuit: the winner, the podium, the races held at a circuit, "
                       "where a circuit is.",
        "scope": "Grand Prix races 1950-2024 as stored in the graph (sprint races are not included). In the 1950s two "
                 "drivers could share one car (same car number); every driver credited with a position is listed.",
        "brief": {"row": "Race and circuit facts", "new_vs_ms2": True, "multi_hop": True, "multi_entity": False},
        "metrics": {
            "circuit_location": metric([r"\bwhere is\b", r"\blocated\b", r"\bwhich (country|city)\b", r"\blocation\b"],
                                       ["circuit"]),
            "circuit_race_count": metric([r"\bhow many (races|grands? prix)\b"], ["circuit"], YEARS),
            "races_at_circuit": metric([r"\bwhich races\b", r"\braces (were )?held\b", r"\bhosted\b", r"\blist\b"],
                                       ["circuit"], YEARS, "subgraph"),
            "podium": metric([r"\bpodiums?\b", r"\btop (3|three)\b"], ["race"], [], "subgraph"),
            "winner": metric([r"\bwon\b", r"\bwinner\b", r"\bwins?\b"], ["race"], [], "subgraph"),
        },
        "default_metric": "winner",
        "examples": [
            ("Who won the 2019 German Grand Prix?", "winner"),
            ("Who was on the podium at the 2021 Abu Dhabi Grand Prix?", "podium"),
            ("Which races were held at Imola between 2020 and 2024?", "races_at_circuit"),
            ("Where is the Suzuka circuit?", "circuit_location"),
        ],
    },
    "qualifying_grid": {
        "description": "Qualifying and the starting grid: pole positions, places gained from grid to finish, "
                       "Q3 appearances, the qualifying order of a race.",
        "scope": "Pole = fastest in qualifying (qualifying data 1994-2024, Q3 from 2006); places gained use the "
                 "actual starting grid, and a pit-lane start counts as starting behind the last grid slot.",
        "brief": {"row": "Qualifying and grid", "new_vs_ms2": True, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "most_gained": metric([r"\bgained\b", r"\bplaces\b", r"\bpositions gained\b", r"\bmade up\b"], ["race"]),
            "q3": metric([r"\bq3\b"], ["driver"], YEARS),
            "poles_count": metric([r"\bhow many poles?\b", r"\bnumber of poles?\b", r"\bhow many pole positions\b"],
                                  ["driver"], ["circuit"] + YEARS),
            "pole_sitter": metric([r"\bpole\b"], ["race"], [], "subgraph"),
            "qualifying_order": metric([r"\bqualifying (result|order)", r"\bwho qualified\b"], ["race"], [], "subgraph"),
        },
        "default_metric": "qualifying_order",
        "examples": [
            ("Which driver gained the most places from the grid at Monza in 2021?", "most_gained"),
            ("Who took pole position at the 2023 Singapore Grand Prix?", "pole_sitter"),
            ("How many pole positions did Verstappen take in 2023?", "poles_count"),
            ("How many times did Albon reach Q3 in 2023?", "q3"),
        ],
    },
    "pit_stops": {
        "description": "Pit stops and strategy: the fastest stop in a race, average stops per driver, "
                       "a driver's stops in a race or a season.",
        "scope": "Pit stops are recorded only for 2011-2024; a stop's duration is the time spent in the pit lane, "
                 "not the stationary time.",
        "brief": {"row": "Pit stops and strategy", "new_vs_ms2": True, "multi_hop": False, "multi_entity": True},
        "metrics": {
            "fastest_stop": metric([r"\bfastest\b", r"\bquickest\b", r"\bshortest\b"], ["race"]),
            "avg_stops": metric([r"\baverage\b", r"\bper driver\b"], ["race"]),
            "stops_list": metric([r"\bshow\b", r"\blist\b", r"\bwhen did\b", r"\bon which laps?\b"],
                                 ["driver", "race"], [], "subgraph"),
            "stop_count": metric([r"\bhow many\b", r"\bnumber of\b"], ["driver"], ["race"] + YEARS),
        },
        "default_metric": "avg_stops",
        "examples": [
            ("What was the fastest pit stop at the 2023 Qatar Grand Prix?", "fastest_stop"),
            ("On average, how many pit stops did drivers make at the 2022 Monaco Grand Prix?", "avg_stops"),
            ("Show Hamilton's pit stops at the 2021 British Grand Prix.", "stops_list"),
            ("How many pit stops did Pérez make in 2022?", "stop_count"),
        ],
    },
    "season_history": {
        "description": "Whole seasons: who scored the most points, which drivers raced (optionally of one nationality "
                       "or team), how many races there were, who changed teams between two seasons.",
        "scope": "Points = Grand Prix points as recorded: before 1991 only a driver's best results counted and sprint "
                 "points (2021-2024) are not in the graph, so totals can differ from the official standings. A renamed "
                 "team (e.g. Renault to Alpine) is a different constructor in the graph, so its drivers count as "
                 "changing teams.",
        "brief": {"row": "Season and history", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "team_changes": metric([r"\bchang(ed|es|ing) teams?\b", r"\bswitch(ed|es)? teams?\b", r"\bteam changes\b",
                                    r"\bmoved teams?\b"], ["year_from", "year_to"], [], "subgraph"),
            "points_leader": metric([r"\bmost points\b", r"\bpoints leader\b", r"\bled the championship\b",
                                     r"\bchampion"], ["season"]),
            "race_count": metric([r"\bhow many races\b", r"\bnumber of races\b", r"\braces were (there|held)\b"],
                                 ["season"]),
            "drivers_list": metric([r"\bdrivers\b", r"\bwho raced\b", r"\bwho drove\b"],
                                   ["season"], ["nationality", "constructor"], "subgraph"),
        },
        "default_metric": "drivers_list",
        "examples": [
            ("Which drivers changed teams between 2020 and 2021?", "team_changes"),
            ("Who scored the most points in 2008?", "points_leader"),
            ("List the drivers who raced in 2024.", "drivers_list"),
            ("How many races were there in the 2021 season?", "race_count"),
        ],
    },
    "fastest_laps": {
        "description": "Fastest race laps: who set the fastest lap in a race, how many a driver set, which driver or "
                       "team set the most, the fastest race lap recorded at a circuit.",
        "scope": "Fastest laps are recorded from 2004; lap records compare only the races in the graph, and a "
                 "circuit's layout may have changed over the years.",
        "brief": {"row": "Extra intent (ours)", "new_vs_ms2": True, "multi_hop": True, "multi_entity": True},
        "metrics": {
            "circuit_record": metric([r"\bever\b", r"\brecord\b", r"\ball[- ]time\b"], ["circuit"], YEARS),
            "fl_list": metric([r"\blist\b", r"\bshow\b", r"\bwhich races\b", r"\bwhere did\b"],
                              ["driver"], YEARS, "subgraph"),
            "count": metric([r"\bhow many\b", r"\bnumber of\b"], ["driver"], ["circuit"] + YEARS),
            "top_team": metric([r"\bwhich (team|constructor)\b"], [], YEARS),
            "top_driver": metric([r"\bwhich driver\b", r"\bwho set the most\b", r"\bmost fastest laps\b"], [], YEARS),
            "race_fastest": metric([r"\bwho set\b", r"\bfastest lap (at|in)\b"], ["race"]),
        },
        "default_metric": "race_fastest",
        "examples": [
            ("Who set the fastest lap at the 2021 Abu Dhabi Grand Prix?", "race_fastest"),
            ("How many fastest laps did Hamilton set in 2020?", "count"),
            ("Which team set the most fastest laps in 2023?", "top_team"),
            ("What is the fastest race lap ever recorded at Monza?", "circuit_record"),
        ],
    },
    "driver_profile": {
        "description": "Facts about the driver as a person and the span of their career: debut, age, birth date, "
                       "nationality, number of seasons. Career totals (starts, wins, podiums) belong to driver_performance.",
        "scope": "Birth dates and nationalities as stored in the graph; ages are at the date of the race.",
        "brief": {"row": "Extra intent (safety margin)", "new_vs_ms2": True, "multi_hop": True, "multi_entity": False},
        "metrics": {
            "age_first_win": metric([r"\bhow old\b", r"\bage\b", r"\byoungest\b"], ["driver"]),
            "debut": metric([r"\bdebut", r"\bfirst (f1 |formula 1 )?race\b"], ["driver"], [], "subgraph"),
            "born": metric([r"\bborn\b", r"\bbirthday\b", r"\bdate of birth\b"], ["driver"]),
            "nationality": metric([r"\bnationality\b", r"\bwhat country\b", r"\bwhich country\b", r"\bwhere is \w+ from\b"],
                                  ["driver"]),
            "seasons": metric([r"\bhow many seasons\b", r"\bseasons\b"], ["driver"]),
            "summary": metric([], ["driver"]),
        },
        "default_metric": "summary",
        "examples": [
            ("When and where did Verstappen make his F1 debut?", "debut"),
            ("How old was Vettel when he won his first race?", "age_first_win"),
            ("When was Lando Norris born?", "born"),
            ("What nationality is Oscar Piastri?", "nationality"),
        ],
    },
    "out_of_scope": {
        "description": "Questions the graph cannot answer (sprints, tyres, salaries, weather, lap-by-lap data) "
                       "or questions that are not about Formula 1.",
        "scope": "The assistant does not have the knowledge to answer this question.",
        "brief": {"row": "Required: out of scope", "new_vs_ms2": True, "multi_hop": False, "multi_entity": False},
        "metrics": {},
        "default_metric": None,
        "examples": [
            ("Who won the sprint race at the 2023 Brazilian Grand Prix?", None),
            ("Which tyre compounds did Verstappen use at Monaco in 2023?", None),
            ("How much does Lewis Hamilton earn per year?", None),
            ("Who won the 2022 FIFA World Cup?", None),
        ],
    },
    "predict_podium": {
        "description": "Predict whether a driver finishes on the podium in a race, optionally with pre-race facts "
                       "(grid position, qualifying gap); opens the prediction view.",
        "scope": "The saved Milestone 1 model (2003-2024 pre-race features, threshold 0.287); "
                 "only races before the predicted one are used.",
        "brief": {"row": "Required: podium prediction", "new_vs_ms2": True, "multi_hop": False, "multi_entity": True},
        "metrics": {
            "predict": metric([r"\bpredict", r"\bchances?\b", r"\bprobability\b", r"\bwill\b", r"\bwould\b"],
                              ["driver", "race"], ["grid_pos", "q1_gap_pct"], "prediction"),
        },
        "default_metric": "predict",
        "examples": [
            ("Predict Norris at the 2024 Miami Grand Prix.", "predict"),
            ("Will Leclerc finish on the podium at Monza in 2024 if he starts from 4th?", "predict"),
            ("What are Albon's chances of a podium at the 2023 Canadian Grand Prix?", "predict"),
            ("Would Alonso get a podium at the 2023 Bahrain Grand Prix starting 5th, 0.4% off the fastest Q1 time?", "predict"),
        ],
    },
}


def pick_metric(intent, question):
    """Return the metric of `intent` whose keywords appear first in `question`, else the intent's default."""
    text = question.lower()
    for name, spec in INTENTS[intent]["metrics"].items():
        if any(re.search(pattern, text) for pattern in spec["keywords"]):
            return name
    return INTENTS[intent]["default_metric"]


def check():
    """Every intent has 4+ different example questions, and the keywords pick the declared metric for each."""
    problems = []
    for intent, spec in INTENTS.items():
        if len(spec["examples"]) < 4:
            problems.append(f"{intent}: only {len(spec['examples'])} examples")
        if spec["default_metric"] is not None and spec["default_metric"] not in spec["metrics"]:
            problems.append(f"{intent}: default metric {spec['default_metric']} is not defined")
        for question, expected in spec["examples"]:
            if expected is not None and expected not in spec["metrics"]:
                problems.append(f"{intent}: example metric {expected} is not defined")
            elif expected is not None and pick_metric(intent, question) != expected:
                problems.append(f"{intent}: '{question}' -> {pick_metric(intent, question)}, expected {expected}")
    return problems


if __name__ == "__main__":
    for intent, spec in INTENTS.items():
        print(f"\n{intent}  [{spec['brief']['row']}]  metrics: {', '.join(spec['metrics']) or '-'}")
        for question, expected in spec["examples"]:
            got = pick_metric(intent, question) if expected is not None else None
            needs = spec["metrics"][got]["required"] if got else []
            print(f"   {question:<100} -> {got or '-':<18} needs {needs}")

    flags = [spec["brief"] for spec in INTENTS.values()]
    print(f"\n{len(INTENTS)} intents | multi-hop: {sum(f['multi_hop'] for f in flags)} (need 3) | "
          f"multi-entity: {sum(f['multi_entity'] for f in flags)} (need 2) | "
          f"new vs MS2: {sum(f['new_vs_ms2'] for f in flags)} (need 6) | "
          f"metrics: {sum(len(s['metrics']) for s in INTENTS.values())}")
    problems = check()
    print("\n".join(problems) if problems else "All examples pick their declared metric.")
