"""Few-shot examples for the answer prompt (step 3.3, decision D20).

Three worked examples, each a real database result (fetched from the graph on 5 Dec 2026) and a hand-written answer
that follows the task rules. None of them is one of our 44 evaluation questions.
  1. a single number          Ferrari podiums in 2004
  2. a list, copied row by row the races at Suzuka 2015-2019 with their winners
  3. not fully answered        wins AND pole positions asked; the result holds only wins
"""
from retrieval.answer_llm import build_context

EXAMPLES = [
    {
        "question": "How many podiums did Ferrari get in 2004?",
        "intent": "constructor_performance", "query": "podiums",
        "names": {"constructor": "Ferrari", "season": "2004"},
        "rows": [{"constructor": "Ferrari", "podium_finishes": 29, "races": 18, "first_season": 2004, "last_season": 2004}],
        "answer": "Ferrari's cars finished on the podium 29 times in 2004, across 18 races. These are Grand Prix results "
                  "only, and each car counts, so two Ferrari cars on the same podium count as two podiums.",
    },
    {
        "question": "Which races were held at Suzuka between 2015 and 2019, and who won them?",
        "intent": "race_facts", "query": "races_at_circuit",
        "names": {"circuit": "Suzuka Circuit (Suzuka)", "year_from": "2015", "year_to": "2019"},
        "rows": [
            {"circuit": "Suzuka Circuit", "season": 2015, "race": "Japanese Grand Prix", "date": "2015-09-27", "winner": ["Lewis Hamilton"], "total_races": 5},
            {"circuit": "Suzuka Circuit", "season": 2016, "race": "Japanese Grand Prix", "date": "2016-10-09", "winner": ["Nico Rosberg"], "total_races": 5},
            {"circuit": "Suzuka Circuit", "season": 2017, "race": "Japanese Grand Prix", "date": "2017-10-08", "winner": ["Lewis Hamilton"], "total_races": 5},
            {"circuit": "Suzuka Circuit", "season": 2018, "race": "Japanese Grand Prix", "date": "2018-10-07", "winner": ["Lewis Hamilton"], "total_races": 5},
            {"circuit": "Suzuka Circuit", "season": 2019, "race": "Japanese Grand Prix", "date": "2019-10-13", "winner": ["Valtteri Bottas"], "total_races": 5},
        ],
        "answer": "Five races were held at Suzuka Circuit from 2015 to 2019, all of them the Japanese Grand Prix:\n"
                  "- 2015 (2015-09-27): Lewis Hamilton\n"
                  "- 2016 (2016-10-09): Nico Rosberg\n"
                  "- 2017 (2017-10-08): Lewis Hamilton\n"
                  "- 2018 (2018-10-07): Lewis Hamilton\n"
                  "- 2019 (2019-10-13): Valtteri Bottas\n"
                  "These are Grand Prix races as stored in the graph; sprint races are not included.",
    },
    {
        "question": "How many wins and pole positions did Alonso get in 2006?",
        "intent": "driver_performance", "query": "wins",
        "names": {"driver": "Fernando Alonso (2001-2024)", "season": "2006"},
        "rows": [{"driver": "Fernando Alonso", "wins": 7, "starts": 18, "first_season": 2006, "last_season": 2006}],
        "answer": "Fernando Alonso won 7 of his 18 starts in 2006. The result does not include pole positions, so I "
                  "cannot say how many he took. The figures are Grand Prix results only (sprint races are not in the "
                  "graph).",
    },
]


def few_shot_examples():
    """[(context, answer)] in the format retrieval.answer_llm.build_messages expects."""
    return [(build_context(e["question"], e["intent"], e["query"], e["names"], e["rows"]), e["answer"]) for e in EXAMPLES]
