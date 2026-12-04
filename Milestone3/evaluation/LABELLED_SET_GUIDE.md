# Writing the labelled intent set (decision D16)

The labelled set measures how well the two intent classifiers work (rule-based, and the LLM classifier). The brief asks for
**at least 50 questions, at least 4 per intent, phrased differently from the classifier examples**. We write **66: 6 per
intent**, in `labelled_intents.csv`. The `intent` column is already filled; write one question per row and your name in
`written_by`.

The classifiers are built from our 44 evaluation questions (decision D46). If the labelled set copies their wording, the
accuracy we report is not honest. So:

## Rules

1. **Do not open** `retrieval/intents.py` or the tracker's *Questions* tab before you finish. Write from the intent
   descriptions below only.
2. **Vary the wording** as real fans would: synonyms ("victories", "rostrum", "got on the podium"), commands ("show me",
   "list"), short and long questions, casual phrasing ("did Max win a lot in 2023?"), a different order of the parts.
   Do not reuse one sentence pattern with other names.
3. **Cover different things inside each intent** (the "covers" list below). Six questions of one intent should not all
   ask about wins.
4. **Use real names and years.** The graph has races from 1950 to 2024; qualifying positions from 1994; pit stops from
   2011; fastest laps mostly from 2004. Mix full names ("Lewis Hamilton"), surnames ("Leclerc"), team names and aliases
   ("Red Bull", "redbull"), circuits by name or city ("Monza", "Silverstone"), and Grand Prix names ("2021 Abu Dhabi
   Grand Prix").
5. **Avoid shared surnames** (Hamilton, Verstappen, Schumacher, Rosberg, Hill, Villeneuve ...) unless you give the first
   name: this set tests the intent, not the name. Ambiguous names are tested in the QA test set.
6. **No follow-ups** ("And in 2020?", "What about Norris?"): they have no intent of their own and are tested in the QA test
   set.
7. If a question could fit two intents, keep it but write the doubt in `notes`. A few borderline questions are useful.

## The intents

| Intent | What it covers |
| --- | --- |
| driver_performance | How a driver did: wins, podiums, points, races started, average finishing position, or the list of their results; in a season, a range of years or at a circuit |
| constructor_performance | How a team did: points, wins, podiums or reliability (finish rate, mechanical failures); in a season, a range of years or at a circuit |
| head_to_head | Two drivers compared in the races they both drove (usually teammates): who finished ahead more often, who scored more points, who out-qualified whom, the races where one beat the other |
| race_facts | One race or one circuit: the winner, the podium, the races held at a circuit (and their winners), how many races a circuit hosted, where a circuit is |
| qualifying_grid | Qualifying and the grid: pole positions of a driver, who took pole in a race, the qualifying order of a race, Q3 appearances, who gained the most places from grid to finish |
| pit_stops | Pit stops: the fastest stop in a race, the average number of stops per driver in a race, a driver's stops in a race, how many stops a driver made in a season |
| season_history | Whole seasons: who scored the most points, which drivers raced (optionally of one nationality or team), how many races there were, who changed teams between two seasons |
| fastest_laps | Fastest race laps: who set it in a race, how many a driver set, which driver or team set the most, the fastest race lap ever at a circuit, the races where a driver set it |
| driver_profile | The driver as a person and their career span: debut, age (e.g. when they first won), birth date, nationality, number of seasons. Career totals like wins belong to driver_performance |
| out_of_scope | What the graph cannot answer: sprint races, tyres, weather, salaries, lap-by-lap data, team principals, cars and engines; and questions that are not about Formula 1 at all. Mix both kinds |
| predict_podium | Whether a driver will finish on the podium in a given race (2003-2024), sometimes with pre-race facts: grid position, gap to the fastest qualifying time, a debut |

When the file is complete, the evaluation script (step 2.6) runs both classifiers on it and reports accuracy and a
confusion matrix for each.
