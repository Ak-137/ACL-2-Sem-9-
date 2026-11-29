# F1 Knowledge Graph — CSEN 903 (ACL) Milestone 2

**Status:** submitted (deadline Tue 17 Nov 2026).
This graph is the foundation for Milestone 3.

## What's in this folder

| File | Submitted? | Role |
|---|---|---|
| `Create_kg.py` | yes | Builds the knowledge graph in Neo4j from the 9 CSVs in this folder |
| `config.txt` | yes | Neo4j credentials, read by key: `URI`, `USERNAME`, `PASSWORD` (the grader's copy also has `DATABASE`) |
| `queries.txt` | yes | Cypher for the 5 verification questions, in the required `//1. Query 1` format |
| (data) | — | The 9 CSVs it reads (`seasons`, `circuits`, `status`, `drivers`, `constructors`, `races`, `results`, `qualifying`, `pit_stops`) are the Kaggle files in `../data/raw/`; copy them next to `Create_kg.py` to run it on its own. Milestone 3 builds the graph straight from `../data/raw/` |

## The graph

- **Entity nodes:** Driver, Constructor, Circuit, Season, Status, Race.
- **Fact nodes:** Result, Qualifying, PitStop (`eventId` = `raceId:driverId:stop`). A fact node links one driver to one race.
- **Relationships:** `(Race)-[:AT_CIRCUIT]->(Circuit)`, `(Race)-[:IN_SEASON]->(Season)`,
  `(Result)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR|HAS_STATUS]->(…)`,
  `(Qualifying)-[:FOR_RACE|BY_DRIVER|FOR_CONSTRUCTOR]->(…)`, `(PitStop)-[:FOR_RACE|BY_DRIVER]->(…)`.
- **Expected size:** 51,113 nodes and 163,510 relationships.

## How `Create_kg.py` works

1. Reads `config.txt` line by line into a dict, by key (so an extra `DATABASE` line is fine; no database name is hardcoded).
2. Reads each CSV and converts every column to the schema type (ints, floats, Neo4j dates, strings). `\N` and empty cells are left out, so the property is simply missing.
3. Creates one uniqueness constraint per node identifier.
4. Loads parents first (Season, Circuit, Status, Driver, Constructor, Race), then the fact nodes (Result, Qualifying, PitStop).
5. Writes nodes with `MERGE` on the identifier + `SET n += props`, and relationships with `MERGE`, in batches of 2,000 rows (`UNWIND`). Re-running creates no duplicates.
6. The link keys (`circuitId`, `raceId`, `driverId`, `constructorId`, `statusId`) are used only to build relationships; they are not stored on Race/Result/Qualifying/PitStop.

## The 5 queries (`queries.txt`)

| # | Question | Returns |
|---|---|---|
| 1 | 2021: each driver's Grand Prix points and wins | Driver, Points, Wins |
| 2 | 2014–2021: constructor reliability (classified finishes ÷ entries, ≥ 100 entries) | Constructor, Entries, Classified, Reliability |
| 3 | Hamilton vs Bottas in races for the same constructor | Constructor, Shared_Races, Hamilton_Ahead, Bottas_Ahead |
| 4 | Monaco (circuitId 6) before 2020: drivers with ≥ 5 starts, average finish, wins | Driver, Starts, Avg_Finish, Wins |
| 5 | Drivers whose primary constructor changed from 2020 to 2021 | Drivers_Changed, Drivers |

## Run it locally

1. Start Neo4j (e.g. Neo4j Desktop) at `neo4j://localhost:7687`, and copy the 9 CSVs from `../data/raw/` into this folder.
2. Put your real password in `config.txt` (add `DATABASE=<name>` if you don't use the default database). Don't commit a real password.
3. `pip install neo4j`
4. `python Create_kg.py` — prints the node count per label, then the totals (expect 51,113 nodes, 163,510 relationships).
5. Paste each query from `queries.txt` into Neo4j Browser.
