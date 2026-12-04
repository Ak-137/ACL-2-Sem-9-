"""The intents of the assistant (decision D7) and the Cypher queries inside each one (decision D8, changed 3 Dec).

An intent is a family of questions, for example "how a driver did". Inside an intent, a language model reads the
question and picks which of the intent's queries answers it (retrieval/query_selector.py). The model only picks a
query id from the list; it never writes Cypher. The queries themselves are in retrieval/templates.py.

For every query this file says:
  description  one line, shown to the language model so it can pick the right query
  required     entity slots the query must get; if one is missing, the assistant asks the user
  optional     entity slots the query may get; if missing, the query uses its default (e.g. the whole career)
  shows        "value" for a calculated answer, "subgraph" for looked-up records (decision D10),
               "prediction" for the podium-prediction view

Each intent also has:
  description  what the intent covers; shown to the language model in the LLM intent classifier (decision D11)
  scope        what the data covers and excludes; added to the answer prompt so the answer states it (Phase 3)
  examples     4 different questions (the 4 evaluation questions of the intent), each with the query that answers it

Entity slots: driver, driver2, constructor, circuit, race, season, year_from, year_to, nationality.
Queries receive IDs and years, never names (decision D34).

Check the examples:   .venv\\Scripts\\python retrieval\\intents.py
"""
YEARS = ["season", "year_from", "year_to"]   # one season, or a range ("2014-2021", "before 2020", "since 2015")


def query(description, required=(), optional=(), shows="value", scope=None):
    """scope: the query's own scope line, only where the intent's line does not fit it (decision D19)."""
    return {"description": description, "required": list(required), "optional": list(optional), "shows": shows,
            "scope": scope}


SEASON_SCOPE = "Grand Prix seasons 1950-2024 as stored in the graph (sprint races are not included)."


def scope_line(intent, query_id=None):
    """The scope stated with an answer: the query's own line if it has one, else the intent's (D19)."""
    own = INTENTS[intent]["queries"].get(query_id, {}).get("scope") if query_id else None
    return own or INTENTS[intent].get("scope")


INTENTS = {
    "driver_performance": {
        "description": "How a driver did: wins, podiums, points, starts or average finish, "
                       "in a season, a range of years or at a circuit.",
        "scope": "Grand Prix results only (sprint races are not in the graph); points as awarded at the time.",
        "brief": {"row": "Driver performance", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "queries": {
            "results_list": query("List a driver's race-by-race results (season, race, team, grid, finish, points), "
                                  "optionally at one circuit or in a season or range of years.",
                                  ["driver"], ["circuit"] + YEARS, "subgraph"),
            "avg_finish": query("A driver's average finishing position, optionally at one circuit or in a season or "
                                "range of years.", ["driver"], ["circuit"] + YEARS),
            "podiums": query("How many podium finishes (1st to 3rd) a driver had, optionally at one circuit or in a "
                             "season or range of years.", ["driver"], ["circuit"] + YEARS),
            "wins": query("How many races a driver won, optionally at one circuit or in a season or range of years.",
                          ["driver"], ["circuit"] + YEARS),
            "points": query("How many points a driver scored, optionally at one circuit or in a season or range of "
                            "years.", ["driver"], ["circuit"] + YEARS),
            "starts": query("How many races a driver started, optionally at one circuit or in a season or range of "
                            "years.", ["driver"], ["circuit"] + YEARS),
            "summary": query("An overview of how a driver did (starts, wins, podiums, points, average finish) when "
                             "the question asks about a driver's results in general.", ["driver"], ["circuit"] + YEARS),
        },
        "examples": [
            ("How many podiums did Leclerc get in 2022?", "podiums"),
            ("How many wins did Lewis Hamilton have at Silverstone before 2020?", "wins"),
            ("What was Alonso's average finishing position at Monaco?", "avg_finish"),
            ("List Max Verstappen's results at Interlagos.", "results_list"),
        ],
    },
    "constructor_performance": {
        "description": "How a team did: points, wins, podiums or reliability, in a season, a range of years or at a circuit.",
        "scope": "Grand Prix results only; each car counts (two cars on the podium = two podiums); reliability is "
                 "given two ways: the share of car starts classified as finished, and the share lost to a mechanical "
                 "failure (Milestone 1's status groups).",
        "brief": {"row": "Constructor performance", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "queries": {
            "reliability": query("How reliable a team was: the share of its car starts that were classified as "
                                 "finished and the share lost to a mechanical failure, optionally at one circuit or in a season or "
                                 "range of years.",
                                 ["constructor"], ["circuit"] + YEARS),
            "podiums": query("How many podium finishes (1st to 3rd) a team's cars had, optionally at one circuit or "
                             "in a season or range of years.", ["constructor"], ["circuit"] + YEARS),
            "wins": query("How many races a team won, optionally at one circuit or in a season or range of years.",
                          ["constructor"], ["circuit"] + YEARS),
            "points": query("How many points a team scored, optionally at one circuit or in a season or range of "
                            "years.", ["constructor"], ["circuit"] + YEARS),
            "summary": query("An overview of how a team did (races, wins, podiums, points) when the question asks "
                             "about a team's results in general.", ["constructor"], ["circuit"] + YEARS),
        },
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
        "queries": {
            "races_list": query("List the races in which the first driver finished ahead of the second driver, "
                                "among the races both drove.", ["driver", "driver2"], ["constructor"] + YEARS,
                                "subgraph"),
            "qualifying": query("How often each of two drivers out-qualified the other, in qualifying sessions both "
                                "took part in.", ["driver", "driver2"], ["constructor"] + YEARS),
            "points": query("How many points each of two drivers scored in the races they both drove.",
                            ["driver", "driver2"], ["constructor"] + YEARS),
            "ahead": query("How often each of two drivers finished ahead of the other in the races they both drove.",
                           ["driver", "driver2"], ["constructor"] + YEARS),
        },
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
        "scope": "Grand Prix races 1950-2024 as stored in the graph (sprint races are not included).",
        "brief": {"row": "Race and circuit facts", "new_vs_ms2": True, "multi_hop": True, "multi_entity": False},
        "queries": {
            "circuit_location": query("Where a circuit is (city and country).", ["circuit"]),
            "circuit_race_count": query("How many races a circuit has hosted, optionally in a range of years.",
                                        ["circuit"], YEARS),
            "races_at_circuit": query("List the races held at a circuit with their winners, optionally in a range of "
                                      "years.", ["circuit"], YEARS, "subgraph"),
            "podium": query("The drivers who finished 1st to 3rd in one race.", ["race"], [], "subgraph"),
            "winner": query("Who won one race.", ["race"], [], "subgraph"),
        },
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
                 "actual starting grid.",
        "brief": {"row": "Qualifying and grid", "new_vs_ms2": True, "multi_hop": True, "multi_entity": True},
        "queries": {
            "most_gained": query("Which driver gained the most places from the starting grid to the finish in one "
                                 "race.", ["race"]),
            "q3": query("How many times a driver reached Q3, optionally in a season or range of years.",
                        ["driver"], YEARS),
            "poles_count": query("How many pole positions a driver took, optionally at one circuit or in a season or "
                                 "range of years.", ["driver"], ["circuit"] + YEARS),
            "pole_sitter": query("Who took pole position in one race's qualifying.", ["race"], [], "subgraph"),
            "qualifying_order": query("The qualifying order of one race (top 10 with Q1, Q2 and Q3 times).",
                                      ["race"], [], "subgraph"),
        },
        "examples": [
            ("Which driver gained the most places from the grid at Monza in 2021?", "most_gained"),
            ("Who took pole position at the 2023 Singapore Grand Prix?", "pole_sitter"),
            ("How many pole positions did Verstappen take in 2023?", "poles_count"),
            ("What was the qualifying order at the 2021 Monaco Grand Prix?", "qualifying_order"),
        ],
    },
    "pit_stops": {
        "description": "Pit stops and strategy: the fastest stop in a race, average stops per driver, "
                       "a driver's stops in a race or a season.",
        "scope": "Pit stops are recorded only for 2011-2024; a stop's duration is the time spent in the pit lane, "
                 "not the stationary time. Stops longer than 5 minutes are not counted: they are cars waiting in the "
                 "pit lane during a red flag (and 3 long garage repairs, 2011-2023).",
        "brief": {"row": "Pit stops and strategy", "new_vs_ms2": True, "multi_hop": False, "multi_entity": True},
        "queries": {
            "fastest_stop": query("The fastest pit stop (shortest pit-lane time) in one race.", ["race"]),
            "avg_stops": query("The average number of pit stops per driver in one race.", ["race"]),
            "stops_list": query("List one driver's pit stops (lap and pit-lane time) in one race.",
                                ["driver", "race"], [], "subgraph"),
            "stop_count": query("How many pit stops a driver made, in one race, a season or a range of years.",
                                ["driver"], ["race"] + YEARS),
        },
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
                 "points (2021-2024) are not in the graph, so totals can differ from the official standings.",
        "brief": {"row": "Season and history", "new_vs_ms2": False, "multi_hop": True, "multi_entity": True},
        "queries": {
            "team_changes": query("Which drivers changed teams between two seasons.", ["year_from", "year_to"], [],
                                  "subgraph", scope=SEASON_SCOPE),
            "points_leader": query("Who scored the most points in a season (drivers ranked by points).", ["season"]),
            "race_count": query("How many races a season had.", ["season"], scope=SEASON_SCOPE),
            "drivers_list": query("List the drivers who raced in a season, optionally of one nationality or for one "
                                  "team.", ["season"], ["nationality", "constructor"], "subgraph", scope=SEASON_SCOPE),
        },
        "examples": [
            ("Which drivers changed teams between 2022 and 2023?", "team_changes"),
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
        "queries": {
            "circuit_record": query("The fastest race lap ever recorded at a circuit, optionally in a range of years.",
                                    ["circuit"], YEARS),
            "fl_list": query("List the races in which a driver set the fastest lap, optionally in a season or range "
                             "of years.", ["driver"], YEARS, "subgraph"),
            "count": query("How many fastest laps a driver set, optionally at one circuit or in a season or range of "
                           "years.", ["driver"], ["circuit"] + YEARS),
            "top_team": query("Which team set the most fastest laps, optionally in a season or range of years.", [],
                              YEARS),
            "top_driver": query("Which driver set the most fastest laps, optionally in a season or range of years.",
                                [], YEARS),
            "race_fastest": query("Who set the fastest lap in one race.", ["race"]),
        },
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
        "queries": {
            "age_first_win": query("How old a driver was when they won their first race.", ["driver"]),
            "debut": query("When and where a driver made their first race start.", ["driver"], [], "subgraph"),
            "born": query("A driver's date of birth.", ["driver"]),
            "nationality": query("A driver's nationality.", ["driver"]),
            "seasons": query("How many seasons a driver raced in, with the first and last season.", ["driver"]),
            "summary": query("An overview of a driver's profile: birth date, nationality, debut, last race, number "
                             "of seasons and starts.", ["driver"]),
        },
        "examples": [
            ("When and where did Max Verstappen make his F1 debut?", "debut"),
            ("How old was Vettel when he won his first race?", "age_first_win"),
            ("When was Lando Norris born?", "born"),
            ("How many seasons did Räikkönen race in Formula 1?", "seasons"),
        ],
    },
    "out_of_scope": {
        "description": "Questions the graph cannot answer (sprints, tyres, salaries, weather, lap-by-lap data) "
                       "or questions that are not about Formula 1.",
        "scope": "The assistant does not have the knowledge to answer this question.",
        "brief": {"row": "Required: out of scope", "new_vs_ms2": True, "multi_hop": False, "multi_entity": False},
        "queries": {},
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
        "queries": {
            "predict": query("Predict whether a driver finishes on the podium in one race.", ["driver", "race"],
                             ["grid_pos", "q1_gap_pct"], "prediction"),
        },
        "examples": [
            ("Predict Norris at the 2024 Miami Grand Prix.", "predict"),
            ("Will Leclerc finish on the podium at Monza in 2024 if he starts from 4th?", "predict"),
            ("What are Piastri's chances of a podium on his debut at the 2023 Bahrain Grand Prix?", "predict"),
            ("Would Alonso get a podium at the 2023 Bahrain Grand Prix starting 5th, 0.4% off the fastest Q1 time?", "predict"),
        ],
    },
}


def check():
    """Every intent has 4+ examples; each example names a query of its intent; and the 4 examples of an intent use 4
    different queries (the evaluation questions must not be about the same thing)."""
    problems = []
    for intent, spec in INTENTS.items():
        if len(spec["examples"]) < 4:
            problems.append(f"{intent}: only {len(spec['examples'])} examples")
        for question, expected in spec["examples"]:
            if expected is not None and expected not in spec["queries"]:
                problems.append(f"{intent}: '{question}' names {expected}, which is not one of its queries")
        used = [expected for _, expected in spec["examples"] if expected is not None]
        if len(spec["queries"]) > 1 and len(set(used)) < len(used):
            problems.append(f"{intent}: two examples use the same query ({used})")
    return problems


if __name__ == "__main__":
    for intent, spec in INTENTS.items():
        print(f"\n{intent}  [{spec['brief']['row']}]  queries: {', '.join(spec['queries']) or '-'}")
        for question, expected in spec["examples"]:
            needs = spec["queries"][expected]["required"] if expected else []
            print(f"   {question:<100} -> {expected or '-':<18} needs {needs}")

    flags = [spec["brief"] for spec in INTENTS.values()]
    print(f"\n{len(INTENTS)} intents | multi-hop: {sum(f['multi_hop'] for f in flags)} (need 3) | "
          f"multi-entity: {sum(f['multi_entity'] for f in flags)} (need 2) | "
          f"new vs MS2: {sum(f['new_vs_ms2'] for f in flags)} (need 6) | "
          f"queries: {sum(len(s['queries']) for s in INTENTS.values())}")
    problems = check()
    print("\n".join(problems) if problems else "All examples name a query of their intent, 4 different queries per intent.")
